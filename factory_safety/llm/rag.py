"""Safety-rule retrieval: Markdown heading chunking + BM25 over CJK bigrams/unigrams."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_CLAUSE = re.compile(r"^\s*\d+(?:\.\d+)+\s")
_TOKEN = re.compile(r"[\u4e00-\u9fff]+|[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    """CJK runs -> unigrams + bigrams; ASCII -> lowercase words/numbers."""
    toks: list[str] = []
    for m in _TOKEN.finditer(text.lower()):
        run = m.group()
        if "\u4e00" <= run[0] <= "\u9fff":
            toks.extend(run)
            toks.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            toks.append(run)
    return toks


def chunk_markdown(md: str, max_chars: int = 600) -> list[tuple[str, str]]:
    """Split by ##/### headings (title = heading path); split long sections by numbered clauses."""
    path: dict[int, str] = {}
    sections: list[tuple[str, list[str]]] = []
    for line in md.splitlines():
        m = _HEADING.match(line)
        if m and len(m.group(1)) >= 2:
            level = len(m.group(1))
            path = {k: v for k, v in path.items() if k < level}
            path[level] = m.group(2)
            sections.append((" > ".join(path[k] for k in sorted(path)), []))
        elif sections:
            sections[-1][1].append(line)

    chunks: list[tuple[str, str]] = []
    for title, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        if len(body) <= max_chars:
            chunks.append((title, body))
            continue
        # group clauses (a clause = numbered line + its continuation lines)
        clauses: list[str] = []
        for line in lines:
            if _CLAUSE.match(line) or not clauses:
                clauses.append(line)
            else:
                clauses[-1] += "\n" + line
        buf = ""
        for cl in (c.strip() for c in clauses):
            if not cl:
                continue
            if buf and len(buf) + len(cl) > max_chars:
                chunks.append((title, buf))
                buf = ""
            buf = f"{buf}\n\n{cl}" if buf else cl
        if buf:
            chunks.append((title, buf))
    return chunks


class BM25RuleRetriever:
    """RuleRetriever over a Markdown regulation file (Okapi BM25, self-implemented)."""

    def __init__(self, path: str = "knowledge/safety_rules.md", k1: float = 1.5, b: float = 0.75) -> None:
        p = Path(path)
        if not p.exists() and not p.is_absolute():
            p = REPO_ROOT / path
        self.path = p
        self.k1, self.b = k1, b
        self.chunks = chunk_markdown(p.read_text(encoding="utf-8"))
        # title is indexed too so heading words ("安全帽佩戴") count
        self._docs = [Counter(tokenize(f"{t}\n{t}\n{x}")) for t, x in self.chunks]
        self._lens = [sum(d.values()) for d in self._docs]
        self._avgdl = (sum(self._lens) / len(self._lens)) if self._lens else 0.0
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _score(self, q: Counter[str], i: int) -> float:
        doc, dl = self._docs[i], self._lens[i]
        s = 0.0
        for term, qf in q.items():
            tf = doc.get(term)
            if not tf:
                continue
            norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            s += self._idf[term] * norm * qf
        return s

    def search(self, query: str, k: int = 3) -> list[tuple[str, str]]:
        q = Counter(tokenize(query))
        if not q or not self.chunks:
            return []
        scored = sorted(((self._score(q, i), i) for i in range(len(self.chunks))), key=lambda x: -x[0])
        return [self.chunks[i] for s, i in scored[:k] if s > 0]


__all__ = ["BM25RuleRetriever", "chunk_markdown", "tokenize"]
