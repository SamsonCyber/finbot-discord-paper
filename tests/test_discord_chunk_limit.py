"""Discord delivery: no chunk may exceed the hard 2000 limit."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from src.gateway.delivery import (
    DISCORD_HARD_LIMIT,
    DISCORD_MSG_LIMIT,
    chunk_text,
    send_chunked_message,
)


class _FakeChannel:
    def __init__(self):
        self.sent = []

    async def send(self, content=None, **kwargs):
        if content is not None:
            assert len(content) <= DISCORD_HARD_LIMIT, len(content)
            self.sent.append(content)
            return SimpleNamespace(id=len(self.sent))
        embed = kwargs.get("embed")
        if embed is not None:
            desc = getattr(embed, "description", "") or ""
            assert len(desc) <= 4096
            self.sent.append(desc)
            return SimpleNamespace(id=len(self.sent))
        raise AssertionError("nothing to send")


def test_send_chunked_respects_hard_limit():
    ch = _FakeChannel()
    text = "\n\n".join(
        f"**Section {i}**\n" + ("detail about the company and ratios " * 40) for i in range(15)
    )
    assert len(text) > DISCORD_MSG_LIMIT * 3

    async def _run():
        return await send_chunked_message(ch, text, max_chunks=12)

    sent_n = asyncio.run(_run())
    assert sent_n >= 3
    assert ch.sent
    for msg in ch.sent:
        assert len(msg) <= DISCORD_HARD_LIMIT


def test_chunk_preserves_sections():
    text = "Intro line\n\n" + ("A" * 2500) + "\n\nTail section about debt"
    chunks = chunk_text(text, limit=1900)
    assert len(chunks) >= 2
    assert all(len(c) <= 1900 for c in chunks)
