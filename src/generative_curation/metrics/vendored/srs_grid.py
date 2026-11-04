"""Self-repetition score (SRS) grid on the intersect1k sample: rows are the generators, columns are the specs.

Same layout as compression_grid.py: the three generators (qwen3-8b-sft, gpt-oss-120b, glm-5.3) by our extraction
spec and the four WRAP rephrase styles, with the rule-based extractors (upstream resiliparse, our fork 0177,
trafilatura) as single-cell reference rows quoted in the caption.

Metric: SRS (Salkar et al. 2022, as used by Shaib et al. 2024), reproducing wrap_compare.srs exactly: per doc,
log(1 + number of cross-document occurrences of its unique word 4-grams), averaged over docs. Higher means more
cross-document repetition. Empty outputs are dropped per cell (n reported).

Uncertainty: WARC-cluster bootstrap (the sample is 100 WARCs x 10 docs), 2,000 resamples, standard deviation.
The score is vectorized so a resample is a sparse product: a binary doc x gram matrix B gives gram document-counts
B^T m for resample multiplicities m, and each doc's cross count is (B (B^T m))[d] - |D_d|.

Outputs: outputs/lpv11_hallucination/intersect1k/srs_grid.{json,tex}. The .tex holds two tables: the full-width
version with bootstrap SDs in each cell, and a compact single-column version without them (SDs go in the caption).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from wrap_compare import INPUT, WRAP_ROOT, load_wrap, srs

ROOT = Path(__file__).resolve().parents[1]
EXTRACT_ROOT = ROOT / "outputs/lpv11_hallucination/intersect1k/extract"
OUT = ROOT / "outputs/lpv11_hallucination/intersect1k/srs_grid"
GENERATORS = {"qwen3-8b-sft": None, "gpt-oss-120b": "gpt-oss-120b", "glm-5.3": "glm-5.3"}  # row -> extract dir
RULE_BASED = {"upstream resiliparse": None, "resiliparse fork 0177 (ours)": "resiliparse-fork-0177", "trafilatura": "trafilatura"}
STYLES = {"WRAP Q/A": "qa", "WRAP easy": "easy", "WRAP medium": "medium", "WRAP hard": "hard"}
SPEC = "our spec"
NGRAM = 4
BOOT_REPS = 2000
BOOT_SEED = 0

LATEX_MODELS = [("Qwen3-8B Distill", "qwen3-8b-sft"), ("GPT-OSS-120B", "gpt-oss-120b"), ("GLM-5.3", "glm-5.3")]
LATEX_STYLES = [("Q/A", "WRAP Q/A"), ("Easy", "WRAP easy"), ("Medium", "WRAP medium"), ("Hard", "WRAP hard")]
LATEX_RULE_BASED = [("Trafilatura", "trafilatura"), ("Resiliparse", "upstream resiliparse"),
                    ("GC Cascade", "resiliparse fork 0177 (ours)")]


def load_extract(name: str) -> dict[str, str]:
    out = {}
    for r in map(json.loads, gzip.open(EXTRACT_ROOT / name / "results.jsonl.gz", "rt")):
        if r.get("error") not in (None, "None", ""):
            continue
        t = (r.get("text") or "").strip()
        if t and t != "None":
            out[r["id"]] = t
    return out


def build_cells(rows: list[dict]) -> dict[tuple[str, str], dict[str, str]]:
    cells = {}
    cells[("qwen3-8b-sft", SPEC)] = {r["warc_record_id"]: r["final_output"] for r in rows}
    cells[("upstream resiliparse", SPEC)] = {r["warc_record_id"]: r["resiliparse_text_fallback"] for r in rows}
    for row, extract_dir in {**GENERATORS, **RULE_BASED}.items():
        if extract_dir is not None:
            cells[(row, SPEC)] = load_extract(extract_dir)
    for gen in GENERATORS:
        for col, style in STYLES.items():
            texts, _ = load_wrap(WRAP_ROOT / gen / style / "wrap.upstream.jsonl.gz")
            cells[(gen, col)] = texts
    return {key: {i: t for i, t in texts.items() if t and t.strip()} for key, texts in cells.items()}


def srs_bootstrap(texts: dict[str, str], warc_of: dict[str, str], rng: np.random.Generator) -> tuple[float, float]:
    """Point estimate and WARC-cluster bootstrap SD of the SRS over `texts`."""
    ids = list(texts)
    grams: dict[tuple, int] = {}
    doc_idx, gram_idx = [], []
    for di, i in enumerate(ids):
        w = texts[i].split()
        for g in set(zip(*[w[k:] for k in range(NGRAM)])):
            gram_idx.append(grams.setdefault(g, len(grams)))
            doc_idx.append(di)
    doc_idx, gram_idx = np.array(doc_idx), np.array(gram_idx)
    size = np.bincount(doc_idx, minlength=len(ids)).astype(float)
    warcs = np.array([warc_of[i] for i in ids])
    uw = np.unique(warcs)
    warc_pos = np.searchsorted(uw, warcs)

    def score(m: np.ndarray) -> float:
        total = np.bincount(gram_idx, weights=m[doc_idx], minlength=len(grams))
        cross = np.bincount(doc_idx, weights=total[gram_idx], minlength=len(ids)) - size
        on = m > 0
        return float(np.sum(m[on] * np.log(cross[on] + 1)) / m.sum())

    point = score(np.ones(len(ids)))
    vals = []
    for _ in range(BOOT_REPS):
        pick = rng.choice(len(uw), len(uw), replace=True)
        vals.append(score(np.bincount(pick, minlength=len(uw)).astype(float)[warc_pos]))
    return point, float(np.std(vals))


def latex(grid: dict[str, dict]) -> str:
    """Two tables: full width with SDs in each cell, and a compact single-column version with SDs in the caption."""

    def value(key: str, with_sd: bool) -> str:
        cell = grid[key]
        return f"{cell['srs']:.2f} {{\\tiny $\\pm$ {cell['sd']:.2f}}}" if with_sd else f"{cell['srs']:.2f}"

    def llm_row(name: str, row: str, with_sd: bool) -> str:
        cols = (SPEC, *[c for _, c in LATEX_STYLES])
        return f"{name:18s} & " + " & ".join(value(f"{row} | {col}", with_sd) for col in cols) + " \\\\"

    rule = "; ".join(f"{name} {grid[f'{row} | {SPEC}']['srs']:.2f} $\\pm$ {grid[f'{row} | {SPEC}']['sd']:.2f}"
                     for name, row in LATEX_RULE_BASED)
    styles = " & ".join(f"\\textbf{{{name}}}" for name, _ in LATEX_STYLES)
    llm_keys = [f"{row} | {col}" for _, row in LATEX_MODELS for col in (SPEC, *[c for _, c in LATEX_STYLES])]
    max_sd = max(grid[k]["sd"] for k in llm_keys)
    lead = ("Self-repetition score~\\citep{salkar-etal-2022-self} of extracted and rephrased text on the same 1{,}000 "
            "Common Crawl pages (lower is less repetitive). Rule-based extractors on the same pages score around 2.75. "
            "Extraction with our spec is indistinguishable from them for every model, while rephrasing raises "
            "cross-document repetition 1.6--3.3$\\times$ higher in every style besides GPT-OSS-120B's Hard.")
    boot = f"WARC-cluster bootstrap over {BOOT_REPS:,} resamples"

    def table(with_sd: bool, tag: str) -> str:
        header = [
            "\\begin{table}[t]", "\\centering", f"\\setlength{{\\tabcolsep}}{{{5 if with_sd else 4}pt}}", "\\footnotesize",
            *(["\\resizebox{\\linewidth}{!}{%"] if with_sd else []),
            "\\begin{tabular}{l | c | cccc}", "\\toprule",
            "\\rowcolor[gray]{0.9} & \\multicolumn{1}{c|}{\\textbf{Extraction}} & \\multicolumn{4}{c}{\\textbf{WRAP Rephrasing}} \\\\",
            f"\\rowcolor[gray]{{0.9}} \\textbf{{Model}} & \\textbf{{Our Spec}} & {styles} \\\\",
            "\\midrule",
        ]
        body = [llm_row(name, row, with_sd) for name, row in LATEX_MODELS]
        footer = ["\\bottomrule", *(["\\end{tabular}%", "}"] if with_sd else ["\\end{tabular}"])]
        take = f" $\\pm$ is the {boot}." if with_sd else f" Bootstrap standard deviations ({boot}) are at most {max_sd:.2f}."
        return "\n".join([
            *header, *body, *footer, f"% rule-based extractors on the same pages: {rule}", "\\vspace{-6pt}",
            f"\\caption{{{lead}{take}}}", f"\\label{{{tag}}}", "\\end{table}",
        ])

    return "\n\n".join([table(True, "tab:srs-grid"), table(False, "tab:srs-grid-compact")]) + "\n"


def main() -> None:
    rows = [json.loads(line) for line in gzip.open(INPUT, "rt")]
    warc_of = {r["warc_record_id"]: r["warc_hash"] for r in rows}
    cells = build_cells(rows)
    check = srs(list(cells[("upstream resiliparse", SPEC)].values()))
    rng = np.random.default_rng(BOOT_SEED)
    grid = {}
    print(f"{'cell':44s} {'n':>5s} {'SRS':>6s} {'SD':>6s}   (wrap_compare.srs on upstream = {check:.3f})")
    for (row, col), texts in cells.items():
        point, sd = srs_bootstrap(texts, warc_of, rng)
        grid[f"{row} | {col}"] = {"n": len(texts), "srs": round(point, 3), "sd": round(sd, 3)}
        print(f"{row + ' | ' + col:44s} {len(texts):5d} {point:6.3f} {sd:6.3f}")
    assert abs(grid[f"upstream resiliparse | {SPEC}"]["srs"] - check) < 1e-6
    json.dump({"ngram": NGRAM, "bootstrap": {"reps": BOOT_REPS, "seed": BOOT_SEED, "unit": "warc"}, "cells": grid},
              open(OUT.with_suffix(".json"), "w"), indent=1)
    OUT.with_suffix(".tex").write_text(latex(grid))
    print(f"wrote {OUT}.{{json,tex}}")


if __name__ == "__main__":
    main()
