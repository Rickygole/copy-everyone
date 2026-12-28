# copy-everyone

Fork it, fill in your own profile, and let it find jobs, tailor your resume, and apply for you.

`copy-everyone` is a self-hosted, automated job-application system (CLI name: `careerops`). It sources roles from public ATS boards (Greenhouse, Lever, Ashby, Workable, SmartRecruiters), scores them against **your** master resume, tailors a resume per job, fills application forms, and tracks everything in a local SQLite database with a local web dashboard.

Everything runs on your machine. Your resume, profile, answers and database never leave it, and they are git-ignored so a fork never publishes them.

## What it does
`source jobs -> dedupe -> score fit -> tailor resume -> fill form -> verify -> submit -> track`

- **Honest by design.** Answers come only from your profile and your CV. If it cannot answer truthfully, the job goes to a "needs you" queue instead of being guessed. A second reviewer pass checks every form before submit.
- **Auto-apply.** Greenhouse via Python; Lever/Ashby/Workable/SmartRecruiters via Claude in Chrome (see `docs/`).
- **Guardrails.** Per-company cap, circuit breaker, a `STOP` file kill switch, a run lock, and a hard rule never to solve CAPTCHAs, create accounts, or type passwords for you.
- **Dashboard.** Local website: pipeline board, approvals, needs-you, apply-myself, outcomes.

## Quick start
```bash
git clone https://github.com/<you>/copy-everyone && cd copy-everyone
bash scripts/setup.sh                          # installs uv + dependencies
cp .env.example .env                           # your SMTP/IMAP app password (optional)
cp config/profile.example.yaml config/profile.yaml   # fill in YOUR details
# put your master resume in data/ (see docs/ARCHITECTURE.md), then:
uv run careerops doctor
uv run careerops source && uv run careerops fit
uv run careerops web                           # dashboard on 127.0.0.1:8787
```
Fastest start: open this repo in Claude Code and paste the prompt in `MASTER_PROMPT.md`. It sets everything up and runs it for you.

Edit `config/search.yaml` for your target roles, locations, fit bar and per-company cap.

## Important
- **Use it truthfully.** Only put facts that are true in your profile and CV. Do not use it to fabricate experience, and respect each employer's rules on automated or AI-assisted applications.
- **You are responsible for what is submitted in your name.** Start in dry-run, review the first applications by hand, then go live deliberately.
- Some tests expect a filled `config/profile.yaml` and a master resume in `data/`; a fresh clone will fail those until you add yours.
- Not affiliated with any employer or ATS vendor.

## License
MIT. See `LICENSE`.
