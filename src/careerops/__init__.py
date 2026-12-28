"""careerops: personal automated job-application system (lazy-apply).

Pipeline: discover companies -> source jobs (ATS JSON) -> dedup -> score/filter
(local LLM) -> tailor resume + cover letter -> render PDF -> auto-fill (dry-run)
-> track (SQLite) -> daily digest email.

All apply/submit code defaults to dry-run. No live submissions during build.
"""

__version__ = "0.1.0"


def _strip_dead_node_preload() -> None:
    """Strip a ``NODE_OPTIONS`` ``--require``/``--import`` preload whose target
    file no longer exists, before anything in this process launches a Node
    subprocess (Playwright's browser driver in ``render.py`` and
    ``apply/_driver.py``).

    Host/dev shells sometimes inject
    ``NODE_OPTIONS=--require=/var/folders/.../T/.../restore-node-options.cjs``.
    When that temp file is purged (macOS clears ``/var/folders/.../T/``), EVERY
    Node process -- including Playwright's driver -- crashes on startup
    ("Connection closed while reading from the driver"), silently failing every
    single application. Running this once at package import keeps all downstream
    browser launches clean while preserving any other ``NODE_OPTIONS`` (e.g.
    ``--max-old-space-size``). No-op when unset or all preloads still exist.
    """
    import os
    import re
    import shlex

    opts = os.environ.get("NODE_OPTIONS")
    if not opts:
        return
    try:
        tokens = shlex.split(opts)
    except ValueError:
        return
    kept: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        m = re.match(r"^--(?:require|import)=(.+)$", tok)
        if m and not os.path.exists(m.group(1)):
            i += 1
            continue
        if tok in ("--require", "--import") and i + 1 < len(tokens) \
                and not os.path.exists(tokens[i + 1]):
            i += 2
            continue
        kept.append(tok)
        i += 1
    new = " ".join(kept)
    if new != opts:
        if new:
            os.environ["NODE_OPTIONS"] = new
        else:
            os.environ.pop("NODE_OPTIONS", None)


_strip_dead_node_preload()
