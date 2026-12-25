"""Active Tool Discovery router for scaling LLM agents to 100+ tools.

Instead of injecting every tool JSON schema into the system prompt on every turn,
the router indexes tool names, descriptions, and tags with BM25 and dynamically
retrieves only the Top-K relevant tool schemas per user query—dramatically reducing
prompt token overhead while maintaining tool discovery recall.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    tags: tuple[str, ...] = ()

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def approx_tokens(self) -> int:
        """Conservative token estimate (~4 chars/token) for JSON schema budgeting."""
        raw = json.dumps(self.to_openai_schema(), ensure_ascii=False)
        return max(1, math.ceil(len(raw) / 4.0))


class ActiveToolRouter:
    """BM25-indexed dynamic tool discovery router with token-budget reporting."""

    def __init__(self, tools: Sequence[ToolSpec]) -> None:
        if not tools:
            raise ValueError("ActiveToolRouter requires at least one ToolSpec.")
        self.tools = list(tools)
        self._docs = [
            _tokenize(f"{t.name} {t.name.replace('_', ' ')} {t.description} {' '.join(t.tags)}")
            for t in self.tools
        ]
        self._counts = [Counter(toks) for toks in self._docs]
        self._n = len(self.tools)
        self._avgdl = sum(len(toks) for toks in self._docs) / self._n
        self._dfs: Counter[str] = Counter()
        for c in self._counts:
            self._dfs.update(c.keys())

    def discover(self, query: str, top_k: int = 5) -> list[ToolSpec]:
        q_tokens = _tokenize(query)
        scored: list[tuple[float, int]] = []
        for i, c in enumerate(self._counts):
            score = 0.0
            dl = len(self._docs[i])
            for term in q_tokens:
                tf = c.get(term, 0)
                if not tf:
                    continue
                df = self._dfs[term]
                idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
                norm = 1.0 - 0.75 + 0.75 * dl / max(self._avgdl, 1e-9)
                score += idf * (tf * 2.5) / (tf + 1.5 * norm)
            scored.append((score, i))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self.tools[i] for _, i in scored[:top_k]]

    def token_budget_comparison(self, query: str, top_k: int = 5) -> dict[str, float]:
        """Compare prompt schema tokens between full injection and active discovery."""
        full_tokens = sum(t.approx_tokens() for t in self.tools)
        selected = self.discover(query, top_k=top_k)
        routed_tokens = sum(t.approx_tokens() for t in selected)
        return {
            "total_tools": float(self._n),
            "selected_tools": float(len(selected)),
            "full_injection_tokens": float(full_tokens),
            "active_discovery_tokens": float(routed_tokens),
            "compression_ratio": full_tokens / max(routed_tokens, 1),
        }
