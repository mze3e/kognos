"""Kognos: governed knowledge and context layer for AI agents.

Part of the Kognita ecosystem. This is an early alpha scaffold.
"""

from __future__ import annotations

__version__ = "0.0.1"

NAME = "Kognos"
STATUS = "early alpha"


def describe() -> dict[str, str]:
    """Return a short description of this package and its release status."""
    return {
        "name": NAME,
        "version": __version__,
        "status": STATUS,
        "summary": (
            "Governed knowledge and context layer for AI agents. "
            "Markdown vault in Git, zero-Docker embedded SQLite index, "
            "and Kognita-enforced MCP access."
        ),
        "homepage": "https://github.com/mze3e/kognos",
    }


__all__ = ["NAME", "STATUS", "__version__", "describe"]
