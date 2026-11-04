"""Diversity metrics for WRAP rephrases of the intersect1k sample, per generator and style.

Arms compared: the two extractor baselines (upstream resiliparse with fallback, lpv11) and every
wrap/<model>/<style>/wrap.upstream.jsonl.gz found under the output root. For the Q/A style a
"tags stripped" variant removes the Question:/Answer: scaffold and bold markers to show how much
of the compressibility is the scaffold itself.

Refusal chunks (the generator declined instead of rephrasing) are treated as empty, following the
paper's Appendix B filtering of synthetic outputs; their count is reported per arm.

Metrics (matching the 300-doc run and Shaib et al. 2024):
    CR   gzip compression ratio of the concatenated corpus (higher = more repetitive)
    CR@N same on the first N bytes of each doc, docs shorter than N excluded (length control)
    NGD  sum over n=1..4 of unique/total n-grams
    SRS  self-repetition score: mean log(1 + cross-doc occurrences of each doc's 4-grams)

Usage: python scripts/wrap_compare.py [--model glm-5.3] -> prints a table, writes wrap/<model>/compare.json
(or wrap/compare.json across all models when --model is omitted).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/lpv11_hallucination/intersect1k/input/sample_with_resiliparse.jsonl.gz"
WRAP_ROOT = ROOT / "outputs/lpv11_hallucination/intersect1k/wrap"
FORK_RESULTS = ROOT / "outputs/lpv11_hallucination/intersect1k/extract/resiliparse-fork-0177/results.jsonl.gz"
BASELINES = {"upstream": "resiliparse_text_fallback", "lpv11": "final_output"}
CUTS = (2000, 4000, 8000)

TAGS = re.compile(r"\*\*|^\s*(question|answer)\s*:\s*", re.I | re.M)
REFUSAL = re.compile(
    r"(?i)^\s*(\**)?(i can'?t|i cannot|i'?m not able|i am not able|i'?m unable|i am unable|i'?m sorry|sorry,|"
    r"as an ai|this appears to be (obfuscated|malicious|spam)|i won'?t)"
)


def cr(texts: list[str]) -> float:
    b = " ".join(texts).encode()
    return round(len(b) / len(gzip.compress(b)), 3)


def ngd(texts: list[str]) -> float:
    t = " ".join(texts).split(" ")
    return round(sum(len(set(g)) / len(g) for g in (list(zip(*[t[k:] for k in range(n)])) for n in range(1, 5))), 3)


def srs(texts: list[str], n: int = 4) -> float:
    docs = [set(zip(*[w[k:] for k in range(n)])) for w in (d.split() for d in texts)]
    counts = Counter(g for d in docs for g in d)
    return round(sum(math.log(sum(counts[g] for g in d) - len(d) + 1) for d in docs) / len(docs), 3)


def cut(texts: list[str], n: int) -> list[str]:
    return [t.encode()[:n].decode(errors="ignore") for t in texts if len(t.encode()) >= n]


def metrics(texts: list[str]) -> dict:
    texts = [t for t in texts if t.strip()]
    out = {"n": len(texts), "bytes_per_doc": int(mean(len(t.encode()) for t in texts)),
           "CR": cr(texts), "NGD": ngd(texts), "SRS": srs(texts)}
    for c in CUTS:
        sub = cut(texts, c)
        out[f"CR@{c}"] = cr(sub)
        out[f"n@{c}"] = len(sub)
    return out


def load_wrap(path: Path) -> tuple[dict[str, str], int]:
    """Rebuild each doc from its cached chunks so refusal chunks can be dropped. Returns texts and refusal count."""
    cache_path = path.parent / f"cache.{path.name.split('.')[1]}.jsonl"
    by_doc: dict[str, list[dict]] = {}
    for line in open(cache_path):
        r = json.loads(line)
        by_doc.setdefault(r["id"], []).append(r)
    refusals = 0
    texts = {}
    for i, rs in by_doc.items():
        keep = []
        for r in sorted(rs, key=lambda r: r["k"]):
            if REFUSAL.match(r["out"]):
                refusals += 1
                continue
            if r["out"]:
                keep.append(r["out"])
        texts[i] = "\n\n".join(keep)
    return texts, refusals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="restrict to one wrap/<model>; default all")
    args = ap.parse_args()

    rows = [json.loads(l) for l in gzip.open(INPUT, "rt")]
    ids = sorted(r["warc_record_id"] for r in rows)
    corpora: dict[str, dict[str, str]] = {a: {r["warc_record_id"]: r[col] or "" for r in rows} for a, col in BASELINES.items()}
    if FORK_RESULTS.exists():  # resiliparse Rust fork (0177, markdown mode) as a third rule-based baseline
        corpora["fork-0177 (md)"] = {r["id"]: r["text"] for r in map(json.loads, gzip.open(FORK_RESULTS, "rt"))}
    meta: dict[str, dict] = {}

    models = [WRAP_ROOT / args.model] if args.model else sorted(p for p in WRAP_ROOT.iterdir() if p.is_dir())
    for mdir in models:
        for sdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            for path in sorted(sdir.glob("wrap.*.jsonl.gz")):
                run_path = sdir / f"run.{path.name.split('.')[1]}.json"
                run = json.load(open(run_path)) if run_path.exists() else {}
                if run.get("limit"):
                    continue  # smoke test, not a full run
                texts, refusals = load_wrap(path)
                if len(texts) < len(ids):
                    continue  # incomplete run
                label = f"{mdir.name}/{sdir.name}"
                corpora[label] = texts
                meta[label] = {"refusal_chunks": refusals, "chunks": run.get("chunks"), "usage": run.get("usage"),
                               "elapsed_seconds": run.get("elapsed_seconds")}
                if sdir.name == "qa":
                    corpora[label + " tags stripped"] = {i: TAGS.sub("", t) for i, t in texts.items()}

    results = {}
    hdr = f"{'arm':34s} {'n':>5s} {'B/doc':>6s} {'CR':>6s} " + " ".join(f"{'CR@'+str(c):>7s}" for c in CUTS) + f" {'NGD':>6s} {'SRS':>6s} {'refuse':>6s}"
    print(hdr)
    for label, C in corpora.items():
        m = metrics([C[i] for i in ids])
        m["refusal_chunks"] = meta.get(label, {}).get("refusal_chunks", 0)
        results[label] = m
        print(f"{label:34s} {m['n']:5d} {m['bytes_per_doc']:6d} {m['CR']:6.3f} "
              + " ".join(f"{m[f'CR@{c}']:7.3f}" for c in CUTS)
              + f" {m['NGD']:6.3f} {m['SRS']:6.3f} {m['refusal_chunks']:6d}")
    out = (WRAP_ROOT / args.model / "compare.json") if args.model else (WRAP_ROOT / "compare.json")
    json.dump({"meta": meta, "cuts": CUTS, "metrics": results}, open(out, "w"), indent=1)
    print("->", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
