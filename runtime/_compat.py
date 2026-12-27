"""Compatibility helpers ensuring `main.*` monkeypatches apply across split modules."""

from __future__ import annotations

import sys
from typing import Any, TypeVar

_T = TypeVar("_T")


def resolve_main_attr(name: str, default: _T) -> Any:
    """Return `main.<name>` when `main` is loaded so monkeypatches on `main` stay active."""
    main_mod = sys.modules.get("main")
    if main_mod is not None and hasattr(main_mod, name):
        return getattr(main_mod, name)
    return default
