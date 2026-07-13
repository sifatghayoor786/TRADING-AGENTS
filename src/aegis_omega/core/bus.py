"""Asynchronous event bus with deterministic per-topic ordering.

Events published to a topic are delivered to subscribers in publication
order. Each subscriber gets its own bounded queue so one slow consumer
cannot corrupt ordering for others; overflow is counted and surfaced.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BusStats:
    published: int = 0
    delivered: int = 0
    dropped: int = 0
    by_topic: dict[str, int] = field(default_factory=lambda: defaultdict(int))


class EventBus:
    def __init__(self, maxsize: int = 4096) -> None:
        self._subs: dict[str, list[asyncio.Queue]] = defaultdict(list)
        self._maxsize = maxsize
        self.stats = BusStats()

    def subscribe(self, topic: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self._maxsize)
        self._subs[topic].append(q)
        return q

    def unsubscribe(self, topic: str, queue: asyncio.Queue) -> None:
        if queue in self._subs.get(topic, []):
            self._subs[topic].remove(queue)

    async def publish(self, topic: str, payload: Any) -> None:
        self.stats.published += 1
        self.stats.by_topic[topic] += 1
        for q in self._subs.get(topic, []):
            try:
                q.put_nowait((topic, payload))
                self.stats.delivered += 1
            except asyncio.QueueFull:
                # Deterministic policy: drop-oldest so consumers converge on
                # recent state instead of stalling the producer.
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                q.put_nowait((topic, payload))
                self.stats.dropped += 1

    def publish_sync(self, topic: str, payload: Any) -> None:
        """Publish from synchronous code paths (tests, CLI)."""
        self.stats.published += 1
        self.stats.by_topic[topic] += 1
        for q in self._subs.get(topic, []):
            try:
                q.put_nowait((topic, payload))
                self.stats.delivered += 1
            except asyncio.QueueFull:
                self.stats.dropped += 1
