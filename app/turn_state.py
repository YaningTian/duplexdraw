"""Optional utterance-state classification with deterministic fallback."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.request
from dataclasses import dataclass
from typing import ClassVar

from .scene import clean_speech, incomplete


@dataclass(frozen=True)
class TurnStateDecision:
    state: str  # complete | incomplete | backchannel | empty
    source: str = "rules"
    confidence: float | None = None


class RuleTurnStateProvider:
    _BACKCHANNELS: ClassVar[set[str]] = {
        "嗯", "嗯嗯", "啊", "哦", "好的", "好", "对", "是的"
    }

    async def classify(self, text: str) -> TurnStateDecision:
        raw = text.strip("，。！？,.!? ")
        if raw in self._BACKCHANNELS:
            return TurnStateDecision("backchannel")
        cleaned = clean_speech(text).strip("，。！？,.!? ")
        if not cleaned:
            return TurnStateDecision("empty")
        if cleaned in self._BACKCHANNELS:
            return TurnStateDecision("backchannel")
        if incomplete(text):
            return TurnStateDecision("incomplete")
        return TurnStateDecision("complete")


class TurnStateRouter:
    """Call an optional JSON endpoint, bounded by timeout and circuit breaker."""

    def __init__(self, url: str = "", timeout_ms: int = 250) -> None:
        self.url = url.strip()
        self.timeout = max(0.05, timeout_ms / 1000)
        self.rules = RuleTurnStateProvider()
        self.failures = 0
        self.disabled_until = 0.0

    def _remote(self, text: str) -> TurnStateDecision:
        request = urllib.request.Request(
            self.url,
            data=json.dumps({"text": text}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.load(response)
        state = str(payload.get("state", ""))
        if state not in {"complete", "incomplete", "backchannel", "empty"}:
            raise ValueError("invalid turn-state response")
        confidence = payload.get("confidence")
        return TurnStateDecision(
            state, "remote", float(confidence) if confidence is not None else None
        )

    async def classify(self, text: str) -> TurnStateDecision:
        fallback = await self.rules.classify(text)
        if not self.url or time.monotonic() < self.disabled_until:
            return fallback
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(self._remote, text), timeout=self.timeout + 0.05
            )
            self.failures = 0
            return result
        except Exception:  # noqa: BLE001 - network classifier is strictly optional
            self.failures += 1
            if self.failures >= 3:
                self.disabled_until = time.monotonic() + 30
            return fallback
