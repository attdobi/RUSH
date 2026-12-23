"""How many connections to a provider stay open between two requests.

A study sends up to 128 requests at a time. The OpenAI and Anthropic SDKs keep 100 connections,
Google's keeps 20. Once more than that are open, ``httpcore`` closes each one after its request, so
every request opens a new one: more than 200 a second while a graph and a tree grow side by side.
"""
from __future__ import annotations

from typing import Any

KEPT_OPEN = 1000


def limits() -> Any:
    """Every connection stays open while requests keep coming. An idle one still ends after five seconds."""
    import httpx

    return httpx.Limits(max_connections=KEPT_OPEN, max_keepalive_connections=KEPT_OPEN)
