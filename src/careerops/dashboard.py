"""Status dashboard: CLI table + HTML report."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from . import db, guardrails, paths

console = Console()


def _gather():
    db.init_db()
    with db.connect() as conn:
        status_counts = db.counts_by_status(conn)
        today = guardrails.today()
        today_apps = [dict(r) for r in db.applications_on(conn, today)]
        top = conn.execute(
            "SELECT company, title, score, status FROM jobs "
            "WHERE status='eligible' ORDER BY score DESC LIMIT 15"
        ).fetchall()
        top_eligible = [dict(r) for r in top]
    return status_counts, today, today_apps, top_eligible


def print_report() -> None:
    status_counts, today, today_apps, top_eligible = _gather()

    t = Table(title="Jobs by status")
    t.add_column("status")
    t.add_column("count", justify="right")
    for s, n in sorted(status_counts.items()):
        t.add_row(s, str(n))
    console.print(t)

    console.print(f"\n[bold]Applications today ({today}): {len(today_apps)}[/bold]")
    if today_apps:
        at = Table()
        for col in ("company", "title", "status", "dry_run"):
            at.add_column(col)
        for a in today_apps:
            at.add_row(a["company"], (a["title"] or "")[:45], a["status"],
                       "dry" if a["dry_run"] else "LIVE")
        console.print(at)

    if top_eligible:
        console.print("\n[bold]Top eligible (not yet applied)[/bold]")
        et = Table()
        for col in ("score", "company", "title"):
            et.add_column(col)
        for e in top_eligible:
            et.add_row(f"{e['score']:.0f}" if e["score"] else "-", e["company"],
                       (e["title"] or "")[:50])
        console.print(et)

    if guardrails.kill_switch_active():
        console.print("\n[red]KILL SWITCH ACTIVE (STOP file present)[/red]")


def write_html_report() -> str:
    status_counts, today, today_apps, top_eligible = _gather()
    rows_status = "".join(f"<tr><td>{s}</td><td>{n}</td></tr>" for s, n in sorted(status_counts.items()))
    rows_today = "".join(
        f"<tr><td>{a['company']}</td><td>{(a['title'] or '')[:60]}</td>"
        f"<td>{a['status']}</td><td>{'dry' if a['dry_run'] else 'LIVE'}</td></tr>"
        for a in today_apps
    ) or "<tr><td colspan=4>None yet</td></tr>"
    rows_top = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            f"{e['score']:.0f}" if e["score"] else "-",
            e["company"], (e["title"] or "")[:60])
        for e in top_eligible
    )
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>careerops report {today}</title>
<style>body{{font-family:system-ui,Arial;margin:2rem;color:#111}}
table{{border-collapse:collapse;margin:1rem 0}}td,th{{border:1px solid #ccc;padding:4px 8px}}
h1{{font-size:1.4rem}}h2{{font-size:1.1rem;margin-top:1.5rem}}</style></head>
<body><h1>careerops report - {today}</h1>
<h2>Jobs by status</h2><table><tr><th>status</th><th>count</th></tr>{rows_status}</table>
<h2>Applications today ({len(today_apps)})</h2>
<table><tr><th>company</th><th>title</th><th>status</th><th>mode</th></tr>{rows_today}</table>
<h2>Top eligible</h2><table><tr><th>score</th><th>company</th><th>title</th></tr>{rows_top}</table>
</body></html>"""
    paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.LOGS_DIR / "report.html"
    out.write_text(html, encoding="utf-8")
    return str(out)
