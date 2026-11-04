"""Token-level n-gram support of an extraction against its source page.

A token of the extracted text is *supported* when at least one of the word
n-grams covering it also occurs in the source. Maximal runs of unsupported
tokens are returned as candidate hallucination spans. Requiring only one
covering n-gram (rather than all) makes a single reordering/element boundary
in the extraction invisible: the n-gram starting at the boundary token still
matches, so only genuinely novel runs surface.

Tokens are ``\\w+`` runs, lowercased; the source is HTML-unescaped first so
``don&#39;t`` and ``don't`` tokenize identically.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass

TOKEN_RE = re.compile(r"\w+", re.UNICODE)
HIGHLIGHT_OPEN = "⟦"
HIGHLIGHT_CLOSE = "⟧"


@dataclass(frozen=True)
class UnsupportedSpan:
    """A maximal run of extracted tokens no source n-gram covers."""

    text: str
    start: int
    end: int
    num_tokens: int
    tokens_absent: bool
    """True when not even a single token of the span occurs anywhere in the source."""


def _tokens_with_offsets(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0).lower(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def unsupported_spans(source_html: str, extracted: str, n: int = 3) -> list[UnsupportedSpan]:
    """Runs of extracted tokens not covered by any source word n-gram of size ``n``.

    Support is computed per LINE of the extraction: an n-gram never straddles a line
    break, so a post's last words and the next post's attribution are judged
    separately, and a run never crosses a line. Lines shorter than ``n`` tokens fall
    back to per-token vocabulary presence. (Before this, ~17% of candidates crossed a
    newline and the judge read the boundary itself as a "glue" corruption.)
    """
    source_tokens = [t.lower() for t in TOKEN_RE.findall(html.unescape(source_html))]
    source_ngrams = set(zip(*[source_tokens[i:] for i in range(n)]))
    source_vocab = set(source_tokens)

    spans: list[UnsupportedSpan] = []
    line_start = 0
    for line in extracted.split("\n"):
        toks = [(t, line_start + a, line_start + b) for t, a, b in _tokens_with_offsets(line)]
        line_start += len(line) + 1
        words = [t for t, _, _ in toks]
        if not words:
            continue
        if len(words) < n:
            supported = [w in source_vocab for w in words]
        else:
            supported = [False] * len(words)
            for i in range(len(words) - n + 1):
                if tuple(words[i : i + n]) in source_ngrams:
                    for j in range(i, i + n):
                        supported[j] = True
        run_start: int | None = None
        for i, ok in enumerate(supported + [True]):
            if not ok and run_start is None:
                run_start = i
            elif ok and run_start is not None:
                run = toks[run_start:i]
                start, end = run[0][1], run[-1][2]
                spans.append(
                    UnsupportedSpan(
                        text=extracted[start:end],
                        start=start,
                        end=end,
                        num_tokens=len(run),
                        tokens_absent=not any(w in source_vocab for w, _, _ in run),
                    )
                )
                run_start = None
    return spans


def highlight(extracted: str, spans: list[UnsupportedSpan]) -> str:
    """Wrap each span of ``extracted`` in ⟦ ⟧ markers."""
    out: list[str] = []
    cursor = 0
    for s in spans:
        out.append(extracted[cursor : s.start])
        out.append(f"{HIGHLIGHT_OPEN}{extracted[s.start : s.end]}{HIGHLIGHT_CLOSE}")
        cursor = s.end
    out.append(extracted[cursor:])
    return "".join(out)
