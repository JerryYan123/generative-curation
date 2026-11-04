#!/usr/bin/env python3
"""
CONTENT FIDELITY — a metric that counts only what MR says matters.

Levenshtein punishes surface form: markdown syntax, bold, curly quotes, dashes,
whitespace. MR does not care about any of that. This metric is INVARIANT to
surface form by construction (both sides are stripped of markdown, emphasis,
punctuation style, and whitespace before comparison) and measures the things
that were named as mattering:

  KEPT     recall of the gold's substantive content     (under-extraction — worst sin)
  CLEAN    precision: share of our output that is real  (over-extraction — tolerated)
  CODE     recall of gold's code lines
  MATH     recall of gold's math expressions
  TABLE    recall of gold's table cell content
  WHO      recall of attribution (who said what) in threads/Q&A

Headline = FIDELITY, the harmonic mean of KEPT and CLEAN, with KEPT weighted
2x because MR ranks under-extraction as far worse than over-extraction:
    FIDELITY = 3·KEPT·CLEAN / (2·CLEAN + KEPT)     (F-beta, beta^2 = 2)

Everything is measured on normalized 5-gram shingles, so re-wrapping a
paragraph, fencing a code block, or bolding a name changes nothing.

Usage:
  python scripts/content_fidelity.py --run outputs/marin_devset/<run> [--compare <rival.jsonl>]
  python scripts/content_fidelity.py --run <dir> --gold_json <wmb gold.json>
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------- normalization

_MD_BLOCK = re.compile(r"^\s{0,3}(```+[\w+-]*|#{1,6}\s|>\s?|[-*+]\s|\d+[.)]\s)", re.M)
_MD_INLINE = re.compile(r"(\*\*|__|\*|_|`|~~)")
_TABLE_PIPE = re.compile(r"^\s*\|.*\|\s*$", re.M)
_TABLE_SEP = re.compile(r"^[\s|:\-]+$", re.M)
_LINK = re.compile(r"\[([^\]\n]*)\]\([^)\n]*\)")
# Must look like a real tag and never cross a newline. A bare `<[^>]+>` treats
# the `<` in `i <= 3` as a tag opener and deletes everything up to the next `>`
# anywhere later in the document, which silently erases real content.
_TAG = re.compile(r"</?[a-zA-Z!][^<>\n]{0,300}>")
_PUNCT_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2011": "-", "\u00a0": " ",
    "\u2026": "...", "\u00b7": " ",
})


# Gold writes math as LaTeX source; a rendered extraction writes the symbol.
# `$\mathsf{ACA}_0$` and `ACA₀`, `\kappa` and `κ` are the same mathematics, so
# both sides fold to the command name. Without this, correctly transcribed
# symbols counted as dropped math (two mathoverflow docs were flagged as MATH
# failures while carrying every expression).
_GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "ι": "iota", "κ": "kappa",
    "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "rho",
    "σ": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "χ": "chi",
    "ψ": "psi", "ω": "omega",
    "Γ": "gamma", "Δ": "delta", "Θ": "theta", "Λ": "lambda", "Ξ": "xi",
    "Π": "pi", "Σ": "sigma", "Φ": "phi", "Ψ": "psi", "Ω": "omega",
}
_MATH_SYM = {
    "≤": "leq", "≥": "geq", "≠": "neq", "≈": "approx", "∈": "in", "∉": "notin",
    "×": "times", "→": "to", "∞": "infty", "±": "pm", "·": "cdot",
    "⊂": "subset", "⊆": "subseteq", "∪": "cup", "∩": "cap", "∀": "forall",
    "∃": "exists", "∂": "partial", "∇": "nabla", "∑": "sum", "∏": "prod",
    "∫": "int", "√": "sqrt", "∅": "emptyset", "⇒": "implies", "≡": "equiv",
}
_SCRIPT_DIGITS = {**{c: str(i) for i, c in enumerate("₀₁₂₃₄₅₆₇₈₉")},
                  **{c: str(i) for i, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")},
                  "₊": "+", "₋": "-", "⁺": "+", "⁻": "-"}
# Font and spacing commands carry no mathematics: `\mathsf{ACA}` and `ACA` are
# the same symbol, and the renderer that produced the Unicode never saw them.
_LATEX_STYLE = re.compile(
    r"\\(?:mathsf|mathbb|mathrm|mathbf|mathcal|mathit|mathfrak|textrm|text"
    r"|operatorname|displaystyle|left|right|big|Big|bigg|Bigg|,|;|!|quad|qquad)\b")


def _fold_math(text: str) -> str:
    t = _LATEX_STYLE.sub(" ", text)
    # a subscript digit is a separate token, matching how `_0` reads in LaTeX
    t = "".join(f" {_SCRIPT_DIGITS[c]}" if c in _SCRIPT_DIGITS else c for c in t)
    if any(c in t for c in _GREEK) or any(c in t for c in _MATH_SYM):
        for sym, name in _GREEK.items():
            t = t.replace(sym, f" {name} ")
        for sym, name in _MATH_SYM.items():
            t = t.replace(sym, f" {name} ")
    return t


def normalize(text: str) -> str:
    """Strip everything MR called surface form; keep the words."""
    # fold before NFKC: NFKC maps ₀ to 0 outright, so the subscript would lose
    # its token boundary before it could be given one
    t = unicodedata.normalize("NFKC", _fold_math(text or ""))
    t = _LINK.sub(r"\1", t)
    t = _TAG.sub(" ", t)
    t = _TABLE_SEP.sub(" ", t)
    t = t.translate(_PUNCT_MAP)
    t = _MD_BLOCK.sub(" ", t)
    t = _MD_INLINE.sub("", t)
    t = t.replace("|", " ").replace("$", " ")
    # `_` is a word character, so `Z_2` would survive as one token while its
    # rendered form `Z₂` becomes two. Splitting on it symmetrically also folds
    # snake_case identically on both sides, which costs nothing.
    t = re.sub(r"[^\w\s]", " ", t).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip().lower()


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    w = normalize(text).split()
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _recall(
    gold_units: list[str], pred_shingles: set, pred_norm: str, n: int = 5
) -> float | None:
    """Share of gold units whose content survives in the prediction.

    Units shorter than `n` words cannot be shingle-matched: their tuple is
    shorter than every 5-tuple in `pred_shingles`, so set intersection is
    always empty. Code lines, math expressions, table cells and usernames are
    nearly all shorter than 5 words, so those units are matched by normalized
    substring containment instead. Units that normalize to nothing (a bare
    closing brace) carry no content and leave the denominator entirely.
    """
    if not gold_units:
        return None
    hits = total = 0
    padded = f" {pred_norm} "
    for u in gold_units:
        w = normalize(u).split()
        if not w:
            continue
        total += 1
        if len(w) < n:
            hits += 1 if f" {' '.join(w)} " in padded else 0
        else:
            s = shingles(u, n)
            hits += 1 if len(s & pred_shingles) / len(s) >= 0.5 else 0
    return (hits / total) if total else None


# ---------------------------------------------------------------- category units

# Real code signatures only. The first version matched any line containing a
# parenthesis or semicolon, so ordinary prose ("Paul (writing c. 50 CE) says…")
# scored as code and 293 of 420 devset docs looked code-bearing. Code is
# recognised by (a) declaration keywords, (b) statement punctuation at line end,
# (c) assignment/call syntax, (d) markup/CLI shapes — and then only when such
# lines CLUSTER, because code comes in blocks and prose does not.
_CODE_STRONG = re.compile(
    r"""(?x)
    \b(?:def|class|function|const|let|var|public|private|static|void|int|float|
        return|import|from|package|namespace|struct|enum|interface|elif|
        SELECT|INSERT|UPDATE|DELETE|CREATE\ TABLE)\b
  | ^\s*(?:\#include|\#define|@\w+|\$\s|>>>|\.\.\.\s|sudo\s|npm\s|pip\s|git\s|cd\s|ls\s)
  | [;{}]\s*$
  | ^\s*[\w.\[\]"']+\s*(?:=|\+=|-=|:=|=>|->)\s*\S
  | ^\s*[\w.]+\([^)]*\)\s*[;{,]?\s*$
  | ^\s*</?[a-zA-Z][\w-]*(?:\s+[\w-]+=|\s*/?>)
  | ^\s{4,}\S.*[;{}()\[\]=]
    """
)
# Prose tells: a line reading like a sentence is not code even if it has syntax.
_PROSE_TELL = re.compile(
    r"\b(?:the|this|that|these|those|which|because|however|therefore|although|"
    r"about|would|should|could|there|their|people|really|something)\b", re.I
)
_MATH_SPAN = re.compile(
    r"\$\$(?P<dd>[^$]{2,400}?)\$\$"
    r"|\$(?P<d>[^$\n]{2,200}?)\$"
    r"|\\\((?P<p>.+?)\\\)"
    r"|\\\[(?P<b>.+?)\\\]"
    r"|\\begin\{(?:equation|align|gather|math|displaymath)\*?\}"
    r"(?P<env>.+?)\\end\{(?:equation|align|gather|math|displaymath)\*?\}",
    re.S,
)
# Subscripts count as math only in math shape: braced (`x_{ij}`) or a single-letter
# variable (`L_n`). Bare `[\^_]\{?\w` matched every snake_case identifier, so
# `mysql_fetch_array` and `print_r` scored as mathematics.
_LATEXY = re.compile(r"\\[A-Za-z]+|\^\{?\w|\b[A-Za-z]_\{?\w|_\{")
# `$130 for the low-end model` and `$112,760 per year` are prices, not math.
_CURRENCY = re.compile(r"^\d[\d,]*(?:\.\d+)?\b")
# Code arrows, not relations: `$this->foo =`, `elem =>`.
_CODE_ARROW = re.compile(r"->|=>|\$\w+\s*=|\bfunction\b|\breturn\b")
_MATH_PROSE = re.compile(
    r"\b(?:the|this|that|there|is|are|was|be|for|with|and|per|from|which|map|model|year)\b",
    re.I,
)
_WHO = re.compile(
    r"(?:^|\n)\s*(?:\*\*)?([A-Z][\w .'\-]{1,28})(?:\*\*)?\s*(?:[—–\-|,]|\bsaid\b|\bwrote\b|\bposted\b)",
)


def _code_like(line: str) -> bool:
    s = line.strip()
    if len(s) < 8 or s.endswith((".", "?", "!", ":", ";.")):
        if not s.endswith(";"):
            return False
    if _PROSE_TELL.search(s) and not re.search(r"[{}();=]\s*$|^\s{4,}", line):
        return False
    words = s.split()
    if len(words) > 14 and not re.search(r"[{};=]\s*$", s):
        return False          # long natural-language line
    return bool(_CODE_STRONG.search(line))


def code_units(gold: str, min_run: int = 3) -> list[str]:
    """Lines of real code: fenced blocks, or clusters of >= min_run code-like lines.

    The cluster requirement is what separates code from prose that happens to
    contain syntax. A single `foo(bar)` inside a sentence is prose; three
    consecutive statement lines are a listing.
    """
    lines = (gold or "").splitlines()
    out, in_fence, run = [], False, []
    for line in lines:
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            if len(s) >= 8:
                out.append(s)
            continue
        if _code_like(line):
            run.append(s)
        else:
            if len(run) >= min_run:
                out.extend(run)
            run = []
    if len(run) >= min_run:
        out.extend(run)
    return out


def math_units(gold: str) -> list[str]:
    """Real mathematical expressions only.

    A `$...$` span is only math if it survives three filters that the previous
    version failed: it must not be a price (`$112,760 per year`), must not be
    code (`$this->foo =`), and must not be a run of English caught between two
    unrelated inline-math delimiters. LaTeX commands are accepted directly;
    bare-operator spans must additionally look algebraic rather than sentential.
    """
    out = []
    for m in _MATH_SPAN.finditer(gold or ""):
        payload = (m.groupdict().get("dd") or m.groupdict().get("d")
                   or m.groupdict().get("p") or m.groupdict().get("b")
                   or m.groupdict().get("env") or "").strip()
        if len(payload) < 3:
            continue
        if _CURRENCY.match(payload) or _CODE_ARROW.search(payload):
            continue
        # A `$...$` span in a PHP or JS listing is a variable, not an equation.
        if _code_like(payload) or payload.rstrip().endswith(("=", "+", "-", "*", "/", ",")):
            continue
        # URLs (the path `/` reads as division), embedded markup, and bracket
        # fragments (`row > 0)`) are code caught between two `$` variables.
        if "://" in payload or "www." in payload or re.search(r"<[a-zA-Z/]", payload):
            continue
        if any(payload.count(a) != payload.count(b) for a, b in ("()", "[]")):
            continue
        if _LATEXY.search(payload):
            out.append(payload)
            continue
        # A relation needs operands on both sides of the operator; strip
        # intra-word hyphens first so `Out-of-state Tuition:` is not a relation.
        if not re.search(r"\w\s*[=<>+*/^]\s*\w|\d\s*-\s*\d",
                         re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "", payload)):
            continue
        # No LaTeX: accept only compact algebra — an operator, and at most one
        # English word, so prose spanning two delimiters is rejected.
        if not re.search(r"[=<>+\-*/^]", payload):
            continue
        if len(_MATH_PROSE.findall(payload)) > 1 or len(payload.split()) > 12:
            continue
        out.append(payload)
    return out


def table_units(gold: str) -> list[str]:
    """Cell contents of real tables.

    Pipe rows are unambiguous. Tab-separated rows are not: code is routinely
    tab-indented, so a bare `"\\t" in line` test collected C and Java statements
    and diff headers as table cells. A tab row must therefore carry at least two
    tabs, not look like code, and belong to a group of at least three such rows,
    since a table has a header and body while an indented listing does not.
    """
    lines = (gold or "").splitlines()
    tab_rows = [
        i for i, line in enumerate(lines)
        if line.strip().count("\t") >= 2 and len(line.strip()) >= 20
        and not _code_like(line) and not line.strip().startswith(("---", "+++", "@@", "//", "#"))
    ]
    grouped = set()
    for i in tab_rows:
        near = [j for j in tab_rows if abs(j - i) <= 2]
        if len(near) >= 3:
            grouped.add(i)

    out = []
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("|") and s.count("|") >= 3 and not re.fullmatch(r"[\s|:\-]+", s):
            out.extend(c.strip() for c in s.strip("|").split("|") if len(c.strip()) >= 4)
        elif i in grouped:
            cells = [c.strip() for c in s.split("\t") if len(c.strip()) >= 4]
            # A tab-aligned trailing comment hides the statement from the
            # line-level check, so re-test each cell on its own.
            if not any(_code_like(c) for c in cells):
                out.extend(cells)
    return out if len(out) >= 3 else []


_NOT_A_NAME = {
    "comments", "comment", "update", "updated", "test", "tests", "output", "input",
    "note", "notes", "example", "examples", "usage", "summary", "references",
    "reference", "aim", "objective", "objectives", "introduction", "conclusion",
    "tags", "warning", "solution", "answer", "answers", "question", "questions",
    "result", "results", "edit", "imports", "import", "parameters", "services",
    "parser", "else", "code", "statistics", "tables", "table", "abstract",
    "background", "methods", "discussion", "related", "source", "sources",
    "links", "reply", "quote", "text books", "textbooks", "description",
    "requirements", "prerequisites", "installation", "steps", "step", "options",
    "pros", "cons", "rating", "star rating distribution", "calls", "mailer",
}


def _name_like(nm: str) -> bool:
    """A forum handle, not a heading.

    Single tokens are handles (`bobbym`, `LQ`, `IPet2_9`). Multi-word names must
    be fully title-cased and short, which admits `Persian Cat` and `Jane Lane`
    while rejecting headings like `Persia's tag information`.
    """
    if not (1 < len(nm) <= 28) or nm.endswith((".", "?", "!")):
        return False
    if nm.lower() in _NOT_A_NAME:
        return False
    # `spam.command` is a dotted identifier; `Dr. Wertch` and `Vincent-Lyon.Fr`
    # are people, so only the all-lowercase dotted form is rejected.
    if re.fullmatch(r"[a-z_]\w*(?:\.[a-z_]\w*)+", nm):
        return False
    words = nm.split()
    # `LQ` and `DVK` are handles; `REFERENCES` and `TEXT BOOKS` are section labels.
    if nm.isupper() and (len(words) > 1 or len(nm) > 4):
        return False
    if len(words) > 3:
        return False
    if len(words) == 1:
        return bool(re.fullmatch(r"[A-Za-z][\w.'\-]*", nm))
    return all(re.fullmatch(r"[A-Z][\w.'\-]*", w) for w in words)


def who_units(gold: str) -> list[str]:
    """Speaker attributions, following the convention the gold actually uses.

    Gold writes each post as a bare `Username:` line, with quoted posts marked
    `Username wrote:`. The previous pattern matched any capitalized phrase
    before a comma or dash, so sentence openers like `BTW,` and `Are you saved,`
    counted as speakers — which is why WHO read ~0.12 for every engine.
    """
    names = []
    in_fence = False
    for line in (gold or "").splitlines():
        s = line.strip().strip("*").strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        # `imports:` / `services:` inside a listing are config keys, not speakers.
        # Indented listings carry the same keys without fences; gold never
        # indents a speaker line.
        if in_fence or line.startswith("    "):
            continue
        m = re.fullmatch(r"([\w .'\-]{2,28}?)\s*:", s)
        if m and _name_like(m.group(1).strip()):
            names.append(m.group(1).strip())
            continue
        m = re.match(
            r"(?:originally\s+)?posted\s+by\s+([\w .'\-]{2,28})|"
            r"([\w .'\-]{2,28}?)\s+(?:wrote|said|says|posted|replied)\s*:",
            s, re.I,
        )
        if m:
            nm = (m.group(1) or m.group(2) or "").strip()
            if _name_like(nm):
                names.append(nm)
    seen, out = set(), []
    for nm in names:
        k = nm.lower()
        if k not in seen:
            seen.add(k)
            out.append(nm)
    return out if len(out) >= 2 else []   # only score pages that really have attribution


def content_units(gold: str, min_words: int = 8) -> list[str]:
    """Substantive prose units: sentences long enough to carry meaning."""
    flat = re.sub(r"\s*\n\s*", " \n ", gold or "")
    parts = re.split(r"(?<=[.!?])\s+|\n", flat)
    return [p.strip() for p in parts if len(p.split()) >= min_words]


# ---------------------------------------------------------------- scoring

def score_doc(gold: str, pred: str) -> dict:
    ps = shingles(pred)
    gs = shingles(gold)
    pn = normalize(pred)
    kept = _recall(content_units(gold), ps, pn)
    # CLEAN: share of the prediction's shingles that exist in gold (surface-form
    # invariant, so markdown/emphasis never counts as junk).
    clean = (len(ps & gs) / len(ps)) if ps else None
    out = {
        "KEPT": kept,
        "CLEAN": clean,
        "CODE": _recall(code_units(gold), ps, pn),
        "MATH": _recall(math_units(gold), ps, pn),
        "TABLE": _recall(table_units(gold), ps, pn),
        "WHO": _recall(who_units(gold), ps, pn),
    }
    if kept is not None and clean is not None and (kept + clean) > 0:
        # F-beta with beta^2 = 2 → recall (not losing content) weighted double
        out["FIDELITY"] = 3 * kept * clean / (2 * clean + kept)
    else:
        out["FIDELITY"] = None
    return out


def load_run(path: Path) -> dict[str, str]:
    out = {}
    if path.is_dir() and (path / "records").exists():
        for p in (path / "records").glob("*.json"):
            r = json.loads(p.read_text())
            out[r.get("hid") or p.stem] = r.get("text") or ""
        return out
    files = [path] if path.is_file() else list(path.glob("*.jsonl*"))
    for f in files:
        opener = gzip.open if f.suffix == ".gz" else open
        with opener(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                rid = (r.get("metadata") or {}).get("record_index") or r.get("id")
                out[str(rid)] = r.get("text") or ""
    return out


def aggregate(rows: list[dict]) -> dict:
    keys = ["FIDELITY", "KEPT", "CLEAN", "CODE", "MATH", "TABLE", "WHO"]
    agg = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        agg[k] = (statistics.mean(vals), len(vals)) if vals else (None, 0)
    return agg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--compare", default=None, help="rival predictions jsonl (e.g. Dripper)")
    ap.add_argument("--gold_json", default=None, help="{id: gold} json (WMB); omit for devset")
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    ours = load_run(Path(args.run))
    rival = load_run(Path(args.compare)) if args.compare else {}
    if args.gold_json:
        gold = json.load(open(args.gold_json))
    else:
        from dev.devset.dataset import load_devset
        gold = {}
        for d in load_devset():
            if d.gold:
                g = d.gold_text() if callable(d.gold_text) else d.gold_text
                if g:
                    gold[d.hid] = g

    def pick(store, key):
        v = store.get(key)
        if v is None:
            v = next((x for k, x in store.items() if key in k or k in key), None)
        return v

    ours_rows, rival_rows = [], []
    for key, g in gold.items():
        o = pick(ours, key)
        if o is None:
            continue
        ours_rows.append(score_doc(g, o))
        if rival:
            r = pick(rival, key)
            if r is not None:
                rival_rows.append(score_doc(g, r))

    a = aggregate(ours_rows)
    label = args.label or Path(args.run).name
    print(f"CONTENT FIDELITY — {label}  (n={len(ours_rows)} docs)")
    print("  surface-form invariant: markdown, emphasis, quotes, dashes, whitespace ignored\n")
    if rival_rows:
        b = aggregate(rival_rows)
        print(f"  {'metric':<10}{'OURS':>9}{'RIVAL':>9}{'delta':>9}   n")
        for k in ["FIDELITY", "KEPT", "CLEAN", "CODE", "MATH", "TABLE", "WHO"]:
            (av, an), (bv, bn) = a[k], b[k]
            if av is None or bv is None:
                continue
            flag = "  <-- WIN" if av > bv else ""
            print(f"  {k:<10}{av:>9.4f}{bv:>9.4f}{av-bv:>+9.4f}{an:>5}{flag}")
    else:
        for k in ["FIDELITY", "KEPT", "CLEAN", "CODE", "MATH", "TABLE", "WHO"]:
            v, n = a[k]
            if v is not None:
                print(f"  {k:<10}{v:>9.4f}   (n={n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
