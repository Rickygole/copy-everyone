"""v2 CLI commands. Each module here defines ``register(main)`` and owns its
own commands, so parallel work never collides inside cli.py."""
from __future__ import annotations

import importlib
import pkgutil


def register_all(main) -> None:
    for mod in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        module = importlib.import_module(f"{__name__}.{mod.name}")
        register = getattr(module, "register", None)
        if register:
            register(main)
