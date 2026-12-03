"""Chat memory: sliding window plus extractive running summary of evicted turns."""
from __future__ import annotations
import re
from collections import Counter

STOP = set("the a an and or but of to in on for with as at by from is are was were be been it its this that i you he she we they them my your his her their our me him us do does did have has had will would can could should not no yes so if then than just really very".split())


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)  # rough 4-chars-per-token estimate


class MemoryBuffer:
    def __init__(self, window: int = 6, summary_tokens: int = 60):
        if window < 1:
            raise ValueError("window >= 1")
        self.window, self.summary_tokens = window, summary_tokens
        self.turns: list[dict] = []
        self._evicted: list[dict] = []

    def add(self, role: str, text: str) -> None:
        self.turns.append({"role": role, "text": text})
        while len(self.turns) > self.window:
            self._evicted.append(self.turns.pop(0))

    @staticmethod
    def _key_sentences(texts: list[str], budget_words: int) -> list[str]:
        freq = Counter(w for t in texts for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP)
        scored = []
        for t in texts:
            for s in re.split(r"(?<=[.!?])\s+", t):
                ws = re.findall(r"[a-z0-9]+", s.lower())
                if not ws or len(s) < 25:
                    continue
                sc = sum(freq.get(w, 0) for w in ws if w not in STOP) / len(ws)
                scored.append((sc, s.strip()))
        out, used = [], 0
        for sc, s in sorted(scored, key=lambda x: -x[0]):
            w = len(s.split())
            if used + w > budget_words:
                continue
            out.append(s); used += w
        return out

    def summary(self) -> str:
        if not self._evicted:
            return ""
        return " ".join(self._key_sentences([t["text"] for t in self._evicted], self.summary_tokens))

    def context(self) -> str:
        parts = []
        s = self.summary()
        if s:
            parts.append(f"[summary of earlier turns] {s}")
        parts += [f"{t['role']}: {t['text']}" for t in self.turns]
        return "\n".join(parts)

    def stats(self) -> dict:
        return {"kept_turns": len(self.turns), "evicted_turns": len(self._evicted),
                "kept_tokens": sum(est_tokens(t["text"]) for t in self.turns),
                "summary_tokens": est_tokens(self.summary())}
