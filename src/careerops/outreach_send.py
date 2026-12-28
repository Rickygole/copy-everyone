"""The only place recruiter emails are sent (SMTP via digest.send_email).

outreach.py stays "never sends"; this module sends ONLY rows that a human approved
on the website (or, after calibration, rows prepare queued), and only:
  * between send_time and send_window_end ET on a weekday (else rows roll to the next
    send morning), under guardrails.run_lock(data/.outreach.lock), never with STOP set;
  * to exactly one recipient (no CC/BCC), From == the Gmail account, attachment present
    and < 5 MB (initial emails), 30-90 s apart;
  * after checking Gmail Sent for any mail to that recipient in the last 14 days;
  * with the Message-ID persisted BEFORE SMTP and the row claimed 'sending' first, so
    a crash never double-sends: a row stuck in 'sending' is resolved against Gmail Sent
    (found -> sent, absent -> failed) and never retried automatically.
Large backlogs: at most ``morning_batch_guard`` (default 40) sends per morning; the
rest roll to the next send morning. That is a sender-reputation guard, not a cap on
how many jobs get an email.
"""
from __future__ import annotations

import email.utils
import imaplib
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from . import config, digest, guardrails, outreach_queue as oq, paths, pipeline, verify_email

log = logging.getLogger("careerops.outreach_send")

FROM_ADDR = "you@example.com"
MAX_ATTACH = 5 * 1024 * 1024
SPACING = (30.0, 90.0)
SENT_BOX = '"[Gmail]/Sent Mail"'
DRAFTS_BOX = '"[Gmail]/Drafts"'
SENT_LOOKBACK_DAYS = 14
STUCK_MINUTES = 10
_ADDR = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass
class SendReport:
    sent: list[int] = field(default_factory=list)
    skipped: list[tuple[int, str]] = field(default_factory=list)
    note: str = ""


# --------------------------------------------------------------------------- #
# Gmail Sent lookups (read-only IMAP)
# --------------------------------------------------------------------------- #

def _sent_search(M, *criteria) -> bool:
    typ, _ = M.select(SENT_BOX, readonly=True)
    if typ != "OK":
        raise RuntimeError("cannot open Gmail Sent")
    typ, data = M.search(None, *criteria)
    return typ == "OK" and bool(data and data[0].split())


def sent_to_recently(M, addr: str, now, exclude_mids=()) -> bool:
    """Mail to ``addr`` in Gmail Sent within 14 days, ignoring our own messages in
    ``exclude_mids`` (a follow-up must not be blocked by its own parent)."""
    since = (now - timedelta(days=SENT_LOOKBACK_DAYS)).strftime("%d-%b-%Y")
    typ, _ = M.select(SENT_BOX, readonly=True)
    if typ != "OK":
        raise RuntimeError("cannot open Gmail Sent")
    typ, data = M.search(None, "TO", f'"{addr}"', "SINCE", since)
    ids = (data[0].split() if typ == "OK" and data and data[0] else [])
    if not exclude_mids:
        return bool(ids)
    skip = {m.strip() for m in exclude_mids if m}
    for i in ids[:50]:
        typ, parts = M.fetch(i.decode() if isinstance(i, bytes) else i,
                             "(BODY.PEEK[HEADER.FIELDS (MESSAGE-ID)])")
        blob = b" ".join(p[1] for p in (parts or []) if isinstance(p, tuple)).decode("utf-8", "ignore")
        mid = re.search(r"<[^>]+>", blob)
        if not mid or mid.group(0) not in skip:
            return True
    return False


def sent_with_message_id(M, mid: str) -> bool:
    return _sent_search(M, "HEADER", "Message-ID", f'"{mid}"')


def draft_exists(M, mid: str) -> bool:
    """Is a draft with this Message-ID already in Gmail Drafts? (idempotent re-runs)"""
    typ, _ = M.select(DRAFTS_BOX, readonly=True)
    if typ != "OK":
        raise RuntimeError("cannot open Gmail Drafts")
    typ, data = M.search(None, "HEADER", "Message-ID", f'"{mid}"')
    return typ == "OK" and bool(data and data[0].split())


def append_draft(M, msg) -> None:
    """IMAP APPEND the message to [Gmail]/Drafts with the \\Draft flag. Never SMTP."""
    typ, data = M.append(DRAFTS_BOX, "(\\Draft)", imaplib.Time2Internaldate(time.time()), msg.as_bytes())
    if typ != "OK":
        raise RuntimeError(f"APPEND refused: {typ} {data}")


def reconcile_drafts(conn, M, now) -> list[int]:
    """A drafted row whose Message-ID now sits in Gmail Sent was SENT BY THE USER: mark it sent
    (this is what makes follow-ups and reply tracking possible in drafts mode)."""
    out = []
    for r in conn.execute("SELECT id, message_id FROM outreach WHERE status = 'drafted' "
                          "AND message_id IS NOT NULL").fetchall():
        if sent_with_message_id(M, r["message_id"]):
            conn.execute("UPDATE outreach SET status = 'sent', sent_at = ? WHERE id = ?",
                         (oq.fmt(now), r["id"]))
            pipeline.log_event(conn, r["id"] and conn.execute("SELECT job_id FROM outreach WHERE id = ?",
                                                              (r["id"],)).fetchone()[0], "outreach_sent", str(r["id"]))
            out.append(r["id"])
    conn.commit()
    return out


def resolve_stuck(conn, M, now) -> list[tuple[int, str]]:
    """Rows left in 'sending' by a crash: sent if Gmail Sent has the Message-ID, else failed."""
    out = []
    cut = oq.fmt(now - timedelta(minutes=STUCK_MINUTES))
    for r in conn.execute("SELECT id, message_id FROM outreach WHERE status IN ('sending','unknown') "
                          "AND COALESCE(sent_at, send_after, created_at) <= ?", (cut,)).fetchall():
        if M is None or not r["message_id"]:
            continue
        try:
            found = sent_with_message_id(M, r["message_id"])
        except Exception as e:  # noqa: BLE001
            log.warning("stuck-row check failed: %s", type(e).__name__)
            continue
        if found:
            conn.execute("UPDATE outreach SET status = 'sent', sent_at = ? WHERE id = ?",
                         (oq.fmt(now), r["id"]))
        else:
            conn.execute("UPDATE outreach SET status = 'failed', error = 'crash during send; "
                         "not in Gmail Sent, not retried' WHERE id = ?", (r["id"],))
        out.append((r["id"], "sent" if found else "failed"))
    conn.commit()
    return out


# --------------------------------------------------------------------------- #

def _draft_row(conn, M, r, attachments, in_reply_to, references, rep, clock) -> None:
    """Idempotent: Message-ID is stored BEFORE the APPEND; if a draft with that id already
    exists (a crash between APPEND and the DB write) it is adopted, never duplicated."""
    mid = r["message_id"] or email.utils.make_msgid(domain="gmail.com")
    conn.execute("UPDATE outreach SET message_id = ? WHERE id = ? AND status = 'queued'", (mid, r["id"]))
    conn.commit()
    try:
        if not draft_exists(M, mid):
            built = digest.build_message(r["subject"], r["message"], "", attachments=attachments, to=r["email"],
                                         strict_attachment=True, plain_only=True, message_id=mid,
                                         in_reply_to=in_reply_to, references=references)
            if isinstance(built, dict):
                conn.execute("UPDATE outreach SET status = 'failed', error = ? WHERE id = ?",
                             (str(built.get("reason"))[:300], r["id"]))
                rep.skipped.append((r["id"], f"failed: {built.get('reason')}"))
                conn.commit()
                return
            append_draft(M, built[0])
    except Exception as e:  # noqa: BLE001
        rep.skipped.append((r["id"], f"draft failed: {type(e).__name__}"))
        return                                  # stays queued: the next run retries (idempotent)
    conn.execute("UPDATE outreach SET status = 'drafted', drafted_at = ?, error = NULL WHERE id = ?",
                 (oq.fmt(clock()), r["id"]))
    pipeline.log_event(conn, r["job_id"], "outreach_drafted", str(r["id"]))
    conn.commit()
    rep.sent.append(r["id"])


def _problem(conn, r, c: dict) -> str | None:
    """Reason this row must not be sent now (None = fine). Cancels/fails permanently."""
    addr = (r["email"] or "")
    if not _ADDR.match(addr) or any(ch in addr for ch in ",; \n<>"):
        return "recipient is not exactly one valid address"
    if oq.is_suppressed(conn, addr):
        return "suppressed"
    ev = json.loads(r["evidence"] or "{}")
    dom = (ev.get("domain") or "").lower()
    own = (ev.get("own_address") or "").lower()
    if dom and oq.outreach_find.registrable(addr.rsplit("@", 1)[1].lower()) != dom and addr.lower() != own:
        return "recipient is neither on the company domain nor the stored own-address evidence"
    return oq.recheck(conn, r)


def send_due(conn, *, dry_run: bool = False, now=None, connect=None, sender=None,
             sleep=time.sleep, rng=None, lock_path=None, clock=None, scan=None, prescan=None) -> SendReport:
    """``now`` pins the clock for tests; sent_at is always the real time of the send
    (``clock``, default utcnow) unless a pinned ``now`` is given."""
    c = oq.cfg()
    clock = clock or ((lambda: now) if now is not None else oq.utcnow)
    now = now or oq.utcnow()
    rep = SendReport()
    if oq.drafts_mode(c):                      # temporary rule: the system never SMTP-sends
        rep.note = "outreach.mode is 'drafts': sending is disabled (use `careerops outreach-draft`)"
        return rep
    connect = connect or verify_email.connect
    sender = sender or digest.send_email
    rng = rng or random.Random()
    if guardrails.kill_switch_active():
        rep.note = "STOP is set; nothing sent"
        return rep
    if not c["enabled"] or oq.auto_disabled(conn):
        rep.note = "outreach disabled (config, or switched off by the effectiveness check)"
        return rep
    win = oq.send_window(now)
    if win == "before":
        rep.note = f"before {c['send_time']} ET; nothing sent"
        return rep
    if win == "closed":
        n = 0
        if not dry_run:
            n = conn.execute("UPDATE outreach SET send_after = ? WHERE status = 'queued' "
                             "AND kind IS NOT NULL AND send_after <= ?",
                             (oq.next_send_at(now), oq.fmt(now))).rowcount
            conn.commit()
        rep.note = f"outside the send window; {n} row(s) rolled to the next send morning"
        return rep
    lock = lock_path or (paths.DATA_DIR / ".outreach.lock")
    with guardrails.run_lock(lock):
        return _send_locked(conn, rep, c, now, dry_run, connect, sender, sleep, rng, clock, scan, prescan)


def draft_due(conn, *, dry_run: bool = False, now=None, connect=None, lock_path=None, scan=None,
              prescan=None, clock=None) -> SendReport:
    """Drafts mode: build the SAME message send_due would send and APPEND it to Gmail Drafts
    (flag \\Draft). All gates (caps, rejection/reply checks, Sent dedupe, scans) still run.
    Nothing is ever sent; sent-by-the applicant is detected from Gmail Sent by Message-ID."""
    c = oq.cfg()
    now = now or oq.utcnow()
    clock = clock or (lambda: now)
    rep = SendReport()
    if guardrails.kill_switch_active():
        rep.note = "STOP is set; nothing drafted"
        return rep
    if not c["enabled"] or oq.auto_disabled(conn):
        rep.note = "outreach disabled (config, or switched off by the effectiveness check)"
        return rep
    if not oq.drafts_mode(c):
        rep.note = "outreach.mode is 'send': use outreach-send"
        return rep
    connect = connect or verify_email.connect
    lock = lock_path or (paths.DATA_DIR / ".outreach.lock")
    with guardrails.run_lock(lock):
        return _send_locked(conn, rep, c, now, dry_run, connect, None, lambda s: None, random.Random(),
                            clock, scan, prescan, draft=True)


def _send_locked(conn, rep, c, now, dry_run, connect, sender, sleep, rng, clock, scan=None,
                 prescan=None, draft: bool = False) -> SendReport:
    M = None
    if not dry_run:
        M, err = connect()
        if M is None:
            rep.note = f"Gmail unavailable ({err or 'unknown'}); nothing sent (fail closed)"
            return rep
    try:
        if M is not None:
            resolve_stuck(conn, M, now)
            if draft:
                reconcile_drafts(conn, M, now)
        if prescan is not None and not dry_run:
            try:
                prescan(conn)               # stale-rejection guard: last 24h of mail, ATS senders included
            except Exception as e:  # noqa: BLE001
                rep.note = f"rejection scan failed ({type(e).__name__}); nothing sent (fail closed)"
                return rep
        if scan is not None and not dry_run:
            try:
                scan(conn)                          # replies/bounces right before the batch: FAIL CLOSED
            except Exception as e:  # noqa: BLE001
                rep.note = f"reply scan failed ({type(e).__name__}); nothing sent (fail closed)"
                return rep
        if oq.hard_bounce_today(conn, now):
            rep.note = "a hard bounce happened today; all sending paused until tomorrow"
            return rep
        user = (config.env("SMTP_USERNAME") or "").strip().lower()
        if not dry_run and user != FROM_ADDR and not draft:
            rep.note = "SMTP account is not the expected From address; nothing sent"
            return rep
        imap_user = (verify_email._creds()[0] or "").strip().lower()
        if not dry_run and imap_user != FROM_ADDR:
            rep.note = "IMAP account is not the sending account; cannot dedupe against Sent (fail closed)"
            return rep
        day0 = oq.et_day_start_utc(now)
        sent_today = conn.execute("SELECT COUNT(*) FROM outreach WHERE kind IS NOT NULL AND "
                                  "status = 'sent' AND sent_at >= ?", (day0,)).fetchone()[0]
        pat_today = conn.execute("SELECT COUNT(*) FROM outreach WHERE kind IS NOT NULL AND "
                                 "status = 'sent' AND email_source = 'pattern' AND sent_at >= ?",
                                 (day0,)).fetchone()[0]
        daily, pat_cap = oq.cap(c["daily_cap"]), oq.cap(c["pattern_daily_cap"])
        guard = oq.cap(c["morning_batch_guard"])
        if draft:
            rows = conn.execute("SELECT * FROM outreach WHERE kind IS NOT NULL AND status = 'queued' "
                                "ORDER BY id").fetchall()
        else:
            rows = conn.execute("SELECT * FROM outreach WHERE kind IS NOT NULL AND status = 'queued' "
                                "AND send_after <= ? ORDER BY send_after, id", (oq.fmt(now),)).fetchall()
        first = True
        for r in rows:
            if guardrails.kill_switch_active():
                rep.note = "STOP set mid-run"
                break
            if not draft and ((daily and sent_today >= daily) or (guard and sent_today >= guard)):
                rep.skipped.append((r["id"], "morning batch guard / cap reached; rolled over"))
                if not dry_run:
                    conn.execute("UPDATE outreach SET send_after = ? WHERE id = ? AND status = 'queued'",
                                 (oq.next_send_at(now), r["id"]))
                continue
            why = _problem(conn, r, c)
            if why:
                rep.skipped.append((r["id"], why))
                if not dry_run:
                    conn.execute("UPDATE outreach SET status = 'cancelled', error = ? WHERE id = ? "
                                 "AND status = 'queued'", (why, r["id"]))
                continue
            if r["email_source"] == "pattern":
                if not c["pattern_inference"] or oq.pattern_disabled(conn) or \
                        oq.pattern_domain_bad(conn, r["email"].rsplit("@", 1)[1]):
                    rep.skipped.append((r["id"], "pattern sends disabled"))
                    continue
                if pat_cap and pat_today >= pat_cap:
                    rep.skipped.append((r["id"], "pattern daily cap"))
                    continue
            in_reply_to = references = None
            attachments = None
            if r["kind"] == "followup":
                parent = conn.execute("SELECT * FROM outreach WHERE id = ?", (r["parent_id"],)).fetchone()
                ev = json.loads(r["evidence"] or "{}")
                if parent is None or parent["status"] != "sent" or oq._has_response(conn, parent):
                    rep.skipped.append((r["id"], "reply/rejection arrived; follow-up cancelled"))
                    if not dry_run:
                        conn.execute("UPDATE outreach SET status = 'cancelled', error = 'responded' "
                                     "WHERE id = ?", (r["id"],))
                    continue
                if r["email_source"] == "pattern" and not ev.get("confirmed"):
                    rep.skipped.append((r["id"], "unconfirmed pattern address: no follow-up"))
                    if not dry_run:
                        conn.execute("UPDATE outreach SET status = 'cancelled', error = "
                                     "'unconfirmed pattern address' WHERE id = ?", (r["id"],))
                    continue
                in_reply_to = references = parent["message_id"]
            else:
                p = Path(r["attachment_path"] or "")
                if not r["attachment_path"] or not p.is_file():
                    rep.skipped.append((r["id"], "attachment missing"))
                    if not dry_run:
                        conn.execute("UPDATE outreach SET status = 'failed', error = "
                                     "'attachment missing' WHERE id = ?", (r["id"],))
                    continue
                if p.stat().st_size >= MAX_ATTACH:
                    rep.skipped.append((r["id"], "attachment over 5 MB"))
                    if not dry_run:
                        conn.execute("UPDATE outreach SET status = 'failed', error = "
                                     "'attachment over 5 MB' WHERE id = ?", (r["id"],))
                    continue
                attachments = [(p.name, str(p))]
            if dry_run:
                rep.sent.append(r["id"])
                sent_today += 1
                continue
            if not first and not draft:
                sleep(rng.uniform(*SPACING))
            # re-check STOP and the ET window right before EVERY send, the first one included
            if guardrails.kill_switch_active() or (not draft and oq.send_window(clock()) != "open"):
                rep.note = "STOP set or send window closed before sending; batch stopped"
                break
            first = False
            try:
                excl = ()
                if r["kind"] == "followup":
                    excl = [x[0] for x in conn.execute(
                        "SELECT message_id FROM outreach WHERE lower(email) = ? AND id != ? "
                        "AND message_id IS NOT NULL", (r["email"].lower(), r["id"]))]
                if sent_to_recently(M, r["email"], now, excl):
                    conn.execute("UPDATE outreach SET status = 'cancelled', error = "
                                 "'sent-externally: mail to this address already in Gmail Sent' "
                                 "WHERE id = ?", (r["id"],))
                    conn.commit()
                    rep.skipped.append((r["id"], "sent-externally"))
                    continue
            except Exception as e:  # noqa: BLE001
                rep.note = f"Gmail Sent check failed ({type(e).__name__}); stopped (fail closed)"
                break
            if draft:
                _draft_row(conn, M, r, attachments, in_reply_to, references, rep, clock)
                continue
            mid = email.utils.make_msgid(domain="gmail.com")
            cur = conn.execute("UPDATE outreach SET status = 'sending', message_id = ? "
                               "WHERE id = ? AND status = 'queued'", (mid, r["id"]))
            conn.commit()
            if cur.rowcount != 1:
                rep.skipped.append((r["id"], "claimed elsewhere"))
                continue
            r = conn.execute("SELECT * FROM outreach WHERE id = ?", (r["id"],)).fetchone()  # fresh text
            res = sender(r["subject"], r["message"], "", attachments=attachments, to=r["email"],
                         strict_attachment=True, plain_only=True, message_id=mid,
                         in_reply_to=in_reply_to, references=references)
            if res.get("sent"):
                conn.execute("UPDATE outreach SET status = 'sent', sent_at = ?, error = NULL WHERE id = ?",
                             (oq.fmt(clock()), r["id"]))
                pipeline.log_event(conn, r["job_id"], "outreach_sent", str(r["id"]))
                rep.sent.append(r["id"])
                sent_today += 1
                pat_today += r["email_source"] == "pattern"
                if scan is not None and len(rep.sent) % 10 == 0:
                    try:
                        scan(conn)                  # re-check replies/bounces every 10 sends (warn only)
                    except Exception as e:  # noqa: BLE001
                        log.warning("in-batch reply scan failed: %s", type(e).__name__)
            else:
                reason = str(res.get("reason") or "")
                # refused before the server took the message => failed; anything ambiguous
                # (timeout/disconnect after DATA) => unknown: blocks reuse until Gmail Sent is checked
                definite = re.match(r"(SMTPRecipientsRefused|SMTPSenderRefused|SMTPAuthenticationError|"
                                    r"SMTPConnectError|SMTPHeloError|SMTP not|attachment missing|"
                                    r"SMTP app password)", reason)
                conn.execute("UPDATE outreach SET status = ?, error = ? WHERE id = ?",
                             ("failed" if definite or not reason else "unknown", reason[:300], r["id"]))
                rep.skipped.append((r["id"], f"{'failed' if definite else 'unknown'}: {reason}"))
            conn.commit()
        conn.commit()
    finally:
        if M is not None:
            try:
                M.logout()
            except Exception:  # noqa: BLE001
                pass
    return rep
