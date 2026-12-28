# v2 contract (read this before touching v2 code)

Plan: the approved v2 plan (kept locally, outside the repo).

## Shared pieces (already built — reuse, don't duplicate)
- `db.V2_SCHEMA` / `db.V2_STAGES`: tables `pipeline`, `events`, `outcomes`, `claude_calls`, `outreach` (+ `outreach_suppress`). Created by `db.init_db()`. Add columns only via `db._migrate`.
- `claude_cli.run(prompt, purpose=..., schema=..., tools=(), allowed=())`: the ONLY way to call Claude. It enforces the daily budget, wraps nothing for you — always pass untrusted text through `claude_cli.wrap_untrusted()`. Default = no tools.
- CLI: put new commands in `src/careerops/commands/<name>.py` exposing `register(main)`. Do not edit `cli.py`.

## Pipeline stages (`pipeline.stage`)
`found → (low_fit | flagged | fit_scored) → tailoring → (tailor_failed | awaiting_approval | ready) → applying → (submitted | needs_review | failed)`; `skipped` for manual skips.
- `pipeline.reason` always says why a job is in low_fit/flagged/tailor_failed/needs_review/failed.
- `pipeline.route` ∈ `greenhouse_python`, `chrome`, `manual` (decided when stage becomes `ready`).
- Every transition writes an `events` row (`kind` = new stage or an action such as `navigate`, `submit_clicked`).

## Module ownership
| Module | Owner | Exposes |
|---|---|---|
| `pipeline.py` | core | `company_norm()`, `transition()`, `claim()`, `release_stale()`, `log_event()`, `circuit_open()`, `already_applied_company()` |
| `fit.py` + `commands/fit.py` | fit | `prefilter()`, `score_job()`, `careerops fit` |
| `resume_gate.py`, `tailor_external.py` + `commands/tailor.py` | tailor | `validate_derived()`, `check_pdf()`, `scrub_metadata()`, `tailor_job()`, `careerops tailor-batch` |
| `outcomes.py` + `commands/outcomes.py` | outcomes | `careerops outcomes` |
| `web/` + `commands/web.py` | web | `careerops web` |
| `commands/apply_v2.py` | core | `careerops answer`, `record-result`, `get-code`, `apply-queue` |

## Invariants (tests must cover)
1. One application per company (normalized), ever — checked against `applications` + `pipeline` + `outcomes` before tailoring AND before submit.
2. Every submit path holds `guardrails.run_lock()` and an atomic `claim()`; a `submit_clicked` event is written before any click; a job in `applying` after a crash goes to `needs_review`, never auto-retried.
3. No resume reaches `ready` unless `validate_derived` + `check_pdf` passed.
4. No hidden text, no instructions to screening AIs, no tool names in PDF metadata.
5. Untrusted text only ever reaches Claude inside `wrap_untrusted`.

## What the website reads (web owner)
- `pipeline.reason` for a `needs_review` job blocked on a screener question: `unknown_question: <exact field label>`. The web shows a form for it; the answer goes to `profile.yaml → screener.custom_answers` (a list of `{label, answer}`) and the job moves to `ready`. Work-authorization / sponsorship / citizenship / clearance labels are never answerable from the web.
- A reason that mentions `captcha`, `sms`, `verification code` or `login wall` gets an "Open posting" link.
- Approve sets `approval='approved'`, `stage='ready'` and leaves `route` NULL — whoever claims `ready` jobs decides the route when it is NULL. Reject sets `stage='tailor_failed'`, `reason='rejected at approval: <note>'`.

## Local models, prescreen, outcomes ladder (branch dt/local-models)

### Local models do sorting only
- qwen extraction in `fit.py` runs only when a gate regex (clearance / citizenship / AI-ban / PhD) hits the description. Results are cached in `pipeline.local_json`, keyed by description hash + model. A cold pick on 10 rows went 267 s to 34 s; a repeat takes 0.4 s.
- No SQLite write lock is held across Ollama or Claude calls (`fit.release_lock`), so the Chrome applier can write while `next-job` works.
- The tailor step fetches the full job page first (fixes "no job description to tailor against").

### Prescreen (`src/careerops/prescreen.py`)
- A `rank_score` gate that skips found jobs the free rank score says Claude would not rate >= `positive_fit`. Configured under `prescreen:` in `config/search.yaml`.
- `mode: shadow` is the default and is fully passive: it only logs `prescreen` events. It goes active only with `mode: auto` AND at least 150 Claude-labeled jobs, at least 30 positives (fit >= 65), recall >= 0.98 and 0 audit misses.
- `careerops prescreen-calibrate [--write]` reports the threshold and eligibility (`--write` saves `data/prescreen_calibration.json`). `careerops prescreen-readmit [--all|--job ID]` moves prescreen skips back to `found`.
- Current state: 57 labeled / 14 positives, so not eligible and inert. Evaluation: `rank_score` has Spearman 0.55 with Claude fit and AUC 0.80. The qwen fit rating is useless (0.34, rates everything 72-85), which is why qwen no longer rates fit.

### Inbox outcomes ladder (`outcomes.py`)
1. Rules first. Security / verification-code mail is classed `other`, guarded by any interview, assessment or rejection signal.
2. qwen.
3. Claude whenever qwen confidence < 0.7 or the subject looks like a status mail. If Claude is unavailable the mail stays pending.
4. After 3 real failed Claude attempts, qwen's label is stored (never downgrading interview / assessment / rejection). Budget-blocked calls do not count as attempts.
- Per-purpose daily cap: `budget.purpose_caps.outcome_classify` (default 25) so inbox work cannot starve fit/tailor.
- `careerops outcomes --reclassify-status` re-checks old status mails.

## Recruiter outreach (outreach_queue.py, outreach_find.py, outreach_send.py)
- DRAFTS MODE (temporary rule, `outreach.mode: drafts`, the default): the system NEVER sends recruiter mail. `careerops outreach-draft` builds the exact message `outreach-send` would send (same MIME, Message-ID, resume attached) and IMAP-APPENDs it to `[Gmail]/Drafts` with `\Draft` (status `drafted`, `drafted_at`; idempotent via the stored Message-ID). `outreach-send` and `send_due` refuse while the mode is `drafts`. No calibration approval step (the drafts are the review). All gates still run before drafting. A drafted row whose Message-ID later appears in Gmail Sent is marked `sent` (the applicant sent it); follow-ups are drafted only for such rows. Set `mode: send` to restore automatic sending. launchd: `outreach-draft` at 00:30 and 05:15, after `outreach-prepare`.
- `outreach.py` still never sends (legacy Gmail drafts only; rows with `kind` NULL). Recruiter emails are queue rows in the same `outreach` table (`kind` = `initial`|`followup`; columns added via `db._migrate`; UNIQUE (lower(email), kind)). The ONLY SMTP path is `outreach_send.py` (through `digest.send_email`).
- Eligibility: pipeline stage `submitted` (any fit, `outreach.min_fit`), submitted >= 1 hour ago and <= 60 days ago, not blocklisted, <= `per_company_cap` per company ever, no rejection from that company, address never emailed or suppressed.
- Recipient: ONE person per job. NO GUESSING of any kind: `outreach.pattern_inference` and `outreach.founder_first_guess` are false, and no inferred address is ever queued or sent (the old pattern code is dormant). Every address is found published verbatim on the public web and tied to that person (local part matches the name, or the address sits in that person's own field; role inboxes such as jobs@/careers@/info@ never count). Company-domain addresses are preferred; a person's own gmail/.edu address is allowed only from their own GitHub/site/paper/profile with stored evidence (`evidence.own_address`), and the send-time pin accepts exactly that address. Domain comes from the posting, apply page or ATS page links (final host after redirects, parked/for-sale pages rejected). `email_source` = `published | github | paper | registry | personal_site | linkedin_snippet | social_snippet | yc | hf`. Sources, in order: company site crawl (`outreach_site.py`: sitemap, team/about/contact/careers/press/blog/privacy pages, mailto, Cloudflare/[at] obfuscation, linked PDFs; <=40 pages at 1 req/s, cached), discovery, then `outreach_addr.external` (GitHub org members' profile/commit emails and SECURITY.md/CODEOWNERS, PyPI/npm, arXiv, YC, Hugging Face, personal site, web-search snippets). Search-snippet sources cannot be re-fetched, so they require the full name and address in the snippet. Domain resolution: posting/apply/ATS-page links, then the GitHub org website, then {company}.com/.ai/.io/.co probes; every candidate must, after redirects, name the company, not be parked/for-sale, keep a matching name label and agree with the posting description (>= 4 shared distinctive words); two similar probe survivors are rejected as ambiguous; the evidence URL is stored (`evidence.domain_evidence`). Last resort: the company's own published hiring inbox (careers@/jobs@/recruiting@/talent@/hiring@ on a careers/jobs/contact page, or any non-support/sales/press address the page says to send applications to), `email_source` = `published_hiring_inbox`, greeting "Dear Hiring Team,"; a named person's address always wins. No SMTP probing, no paid lookup APIs. LinkedIn is never fetched.
- Discovery is `claude -p` with only WebSearch/WebFetch (`purpose=recruiter_discovery`, cap in `budget.purpose_caps`); every name/email it returns is re-verified in Python; discovered text reaches compose only as verified fields.
- Calibration: the first `calibration_count` initial emails are `awaiting_approval`; the website `/outreach` is the only approve/edit path (edits append a diff to `config/outreach_style.md`). No Gmail drafts are created.
- Sending: 08:00-10:00 ET weekdays only, under `data/.outreach.lock`, STOP respected, 30-90 s apart, claimed `sending` with the Message-ID stored before SMTP; crashed `sending` rows are resolved against Gmail Sent, never retried. Gmail Sent is checked for the recipient (14 days) before every send. `morning_batch_guard` (40) is a sender-reputation guard: the rest roll to the next morning.
- Safety: replies/bounces (`outcomes.scan_outreach_replies`, matched by Message-ID; any mail from the recipient's company domain counts as a response) suppress the address forever (`outreach_suppress`), suppress the company (`company_replied`), cancel pending follow-ups, and a hard bounce (SMTP 5.x.x status) pauses all sending for the day. Approve and send re-check company rejection and pipeline stage. Follow-ups: one per initial email. The tone is academic and soft with no opt-out line. `careerops outreach-prune` deletes rows older than 12 months (suppression kept).

## STATUS
- Open: prescreen stays inert until enough Claude labels accumulate (57 / 150 now).
- Open: 10 pre-existing test failures depend on the real master resume; they fail on the base commit too.
- Open: Workable and Ashby submit via Chrome (no Python auto-submit; captcha walls).
- Open: forms that need a product sign-up (Sumble-type) go to Needs-you.
