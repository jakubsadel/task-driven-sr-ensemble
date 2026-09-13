from __future__ import annotations


def ensure_typing_self() -> None:
    import typing

    if hasattr(typing, "Self"):
        return
    try:
        from typing_extensions import Self
    except Exception:
        Self = object
    typing.Self = Self
