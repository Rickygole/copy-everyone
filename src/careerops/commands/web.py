"""``careerops web``: the local tracking website, on 127.0.0.1 only."""
from __future__ import annotations

from pathlib import Path

import click


def register(main) -> None:
    @main.command("web")
    @click.option("--port", default=8787, show_default=True, type=click.IntRange(1024, 65535))
    @click.option("--db", "db_path", default=None,
                  type=click.Path(exists=True, dir_okay=False, path_type=Path),
                  help="SQLite file to serve instead of data/career.db (e.g. a copy).")
    def web(port: int, db_path: Path | None) -> None:
        """Serve the tracking website on http://127.0.0.1:PORT (this machine only)."""
        import uvicorn

        from careerops.web.app import create_app
        from careerops.web.security import HOST

        app = create_app(port=port, db_path=db_path)
        click.echo(f"lazy-apply web: http://{HOST}:{port}  (Ctrl-C to stop)")
        uvicorn.run(app, host=HOST, port=port, log_level="warning",
                    proxy_headers=False, server_header=False, date_header=False)
