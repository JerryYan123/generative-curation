# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The rows of the curator-comparison table (``tab:extraction-benchmark``) from its two subset metric CSVs.

A port of small-rephraser@53d3f11 ``scripts/generate_paper_main_table.py`` (sha256 ``fadfef5e…c66``), which
built the table's rows: the same 12 rows, cell formats, best-per-section bold and column padding. One thing
differs. The as-run Zyte extractor labels embed the inference endpoint a model was served from
(``--api-base-http-<host>-<port>-v1``), a private cluster host name; rows here name extractors without that
segment, and :func:`neutral_label` drops it from the CSV labels before matching. The metric CSVs themselves
are read as frozen.
"""

import csv
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

ENDPOINT_RE = re.compile(r"--api-base-http-[^-]+-\d+-v1")
EMPTY_CELL = "---"
SFT_8B_PREFIX = "model--hosted-vllm-small-rephraser-models-qwen3-8b-rephraser-sft-small-final-qwen3-8b-rephraser-sft"
ARTICLE_SUFFIX = "--predict--article-extractor--max-tokens-4096--preproc-body--spec-as-input"
CUSTOM_SUFFIX = "_predict_preproc-body_spec-as-input"


class Section(StrEnum):
    EXISTING = "existing"
    LM_LT_20B = "lm_lt_20b"
    LM_GE_20B = "lm_ge_20b"


SECTION_TITLES = {
    Section.EXISTING: r"Existing Extractors",
    Section.LM_LT_20B: r"LLMs ($<$ 20B)",
    Section.LM_GE_20B: r"LLMs ($\geq$ 20B)",
}


@dataclass(frozen=True)
class PaperRow:
    key: str  # names the row's printed values, e.g. ``qwen3-8b-ours.f1``
    display_name: str
    section: Section
    article_label: str  # extractor label in the Zyte subset CSV, without its endpoint segment
    custom_label: str  # extractor label in the custom-benchmark subset CSV


ROWS = (
    PaperRow("trafilatura", "Trafilatura", Section.EXISTING, "trafilatura", "trafilatura"),
    PaperRow("resiliparse", "Resiliparse", Section.EXISTING, "resiliparse", "resiliparse"),
    PaperRow(
        "qwen3-0.6b",
        "Qwen3-0.6B",
        Section.LM_LT_20B,
        "model--hosted-vllm-Qwen-Qwen3-0.6B" + ARTICLE_SUFFIX,
        "hosted_vllm-qwen-qwen3-0.6b_predict_max_tokens-4096_preproc-body_spec-as-input",
    ),
    PaperRow(
        "qwen3-0.6b-ours",
        "Qwen3-0.6B (Ours)",
        Section.LM_LT_20B,
        "model--hosted-vllm-.-small-rephraser-models-qwen3-0.6b-rephraser-sft-mid-ckpt9400" + ARTICLE_SUFFIX,
        "qwen3-0.6b-sft-mid-ckpt9400" + CUSTOM_SUFFIX,
    ),
    PaperRow(
        "qwen3-1.7b",
        "Qwen3-1.7B",
        Section.LM_LT_20B,
        "model--hosted-vllm-Qwen-Qwen3-1.7B" + ARTICLE_SUFFIX,
        "hosted_vllm-qwen-qwen3-1.7b_predict_max_tokens-4096_preproc-body_spec-as-input",
    ),
    PaperRow(
        "qwen3-1.7b-ours",
        "Qwen3-1.7B (Ours)",
        Section.LM_LT_20B,
        "model--hosted-vllm-.-small-rephraser-models-qwen3-1.7b-rephraser-sft-mid-ckpt9400" + ARTICLE_SUFFIX,
        "qwen3-1.7b-sft-mid-ckpt9400" + CUSTOM_SUFFIX,
    ),
    PaperRow(
        "qwen3-8b",
        "Qwen3-8B",
        Section.LM_LT_20B,
        "model--hosted-vllm-Qwen-Qwen3-8B" + ARTICLE_SUFFIX,
        "hosted_vllm-qwen-qwen3-8b_predict_max_tokens-4096_preproc-body_spec-as-input",
    ),
    PaperRow(
        "qwen3-8b-ours",
        "Qwen3-8B (Ours)",
        Section.LM_LT_20B,
        SFT_8B_PREFIX + ARTICLE_SUFFIX,
        "qwen3-8b-sft-small-final" + CUSTOM_SUFFIX,
    ),
    PaperRow(
        "gpt-oss-20b",
        "GPT-OSS-20B",
        Section.LM_GE_20B,
        "model--together-ai-openai-gpt-oss-20b" + ARTICLE_SUFFIX,
        "together_ai-openai-gpt-oss-20b" + CUSTOM_SUFFIX,
    ),
    PaperRow(
        "gpt-oss-120b",
        "GPT-OSS-120B",
        Section.LM_GE_20B,
        "model--together-ai-openai-gpt-oss-120b" + ARTICLE_SUFFIX,
        "together_ai-openai-gpt-oss-120b" + CUSTOM_SUFFIX,
    ),
    PaperRow(
        "gpt-5.1",
        "GPT-5.1",
        Section.LM_GE_20B,
        "model--openai-gpt-5.1" + ARTICLE_SUFFIX,
        "openai-gpt-5.1" + CUSTOM_SUFFIX,
    ),
    PaperRow(
        "kimi-k2.5-1t",
        "Kimi-K2.5-1T",
        Section.LM_GE_20B,
        "model--together-ai-moonshotai-kimi-k2.5--predict--article-extractor"
        "--max-tokens-32768--preproc-body--spec-as-input",
        "together_ai-moonshotai-kimi-k2.5" + CUSTOM_SUFFIX,
    ),
)

Metrics = Mapping[str, float]


def neutral_label(label: str) -> str:
    """An extractor label without its inference-endpoint segment."""
    return ENDPOINT_RE.sub("", label)


def load_article_metrics(path: Path) -> dict[str, dict[str, float]]:
    """``{neutral label: {f1, f1_std}}`` from the Zyte subset CSV."""
    metrics: dict[str, dict[str, float]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            label = neutral_label(row["extractor_label"])
            if label in metrics:
                raise ValueError(f"{path}: two extractor labels map to {label!r}")
            metrics[label] = {"f1": float(row["f1"]), "f1_std": float(row["f1_std"])}
    return metrics


def load_custom_metrics(path: Path) -> dict[str, dict[str, float]]:
    """``{label: {cp, cp_std, sa, sa_std}}`` from the custom-benchmark subset CSV; empty cells are left out."""
    metrics: dict[str, dict[str, float]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            entry = {}
            for metric in ("cp", "sa"):
                if row.get(metric):
                    entry[metric] = float(row[metric])
                    if row.get(f"{metric}_std"):
                        entry[f"{metric}_std"] = float(row[f"{metric}_std"])
            if entry:
                metrics[neutral_label(row["extractor_label"])] = entry
    return metrics


def tabular_rows(article: Mapping[str, Metrics], custom: Mapping[str, Metrics]) -> list[str]:
    """The tabular's lines from ``\\toprule`` to ``\\bottomrule``, exactly as the as-run generator wrote them."""
    best_f1 = _best_per_section("f1", {r.article_label: r.section for r in ROWS}, article)
    best_cp = _best_per_section("cp", {r.custom_label: r.section for r in ROWS}, custom)
    best_sa = _best_per_section("sa", {r.custom_label: r.section for r in ROWS}, custom)
    rendered = [
        (
            row.section,
            row.display_name,
            _cell(article.get(row.article_label), "f1", best_f1.get(row.section) == row.article_label),
            _cell(custom.get(row.custom_label), "cp", best_cp.get(row.section) == row.custom_label),
            _cell(custom.get(row.custom_label), "sa", best_sa.get(row.section) == row.custom_label),
        )
        for row in ROWS
    ]
    name_width = max(len(r[1]) for r in rendered)
    f1_width = max(len(r[2]) for r in rendered)
    lines = [
        r"\toprule",
        r"\rowcolor[gray]{0.9} & \multicolumn{1}{c|}{\textbf{Article extr.}} & "
        r"\multicolumn{2}{c}{\textbf{Custom benchmark}} \\",
        r"\rowcolor[gray]{0.9} Method & Token F1 $\uparrow$ & Cont. pres. $\uparrow$ & Spec adh. $\uparrow$ \\",
        r"\midrule",
    ]
    for i, section in enumerate(Section):
        if i > 0:
            lines.append(r"\midrule")
        lines.append(rf"\rowcolor[gray]{{0.85}} \multicolumn{{4}}{{l}}{{\textbf{{{SECTION_TITLES[section]}}}}}\\")
        lines += [
            f"{name:<{name_width}} & {f1:<{f1_width}} & {cp} & {sa} \\\\"
            for row_section, name, f1, cp, sa in rendered
            if row_section == section
        ]
    lines.append(r"\bottomrule")
    return lines


def printed_values(article: Mapping[str, Metrics], custom: Mapping[str, Metrics]) -> dict[str, float]:
    """Every value a row prints, keyed ``<row key>.<metric>`` (``f1``, ``cp``, ``sa`` and their ``_std``)."""
    values = {}
    for row in ROWS:
        for metrics in (article.get(row.article_label, {}), custom.get(row.custom_label, {})):
            values |= {f"{row.key}.{name}": value for name, value in metrics.items()}
    return values


def _best_per_section(
    metric: str, sections: Mapping[str, Section], metrics: Mapping[str, Metrics]
) -> dict[Section, str]:
    """``{section: label}`` of the highest ``metric``; the first row wins a tie, as in the as-run generator."""
    best: dict[Section, tuple[float, str]] = {}
    for label, section in sections.items():
        value = metrics.get(label, {}).get(metric)
        if value is not None and (section not in best or value > best[section][0]):
            best[section] = (value, label)
    return {section: label for section, (_, label) in best.items()}


def _cell(metrics: Metrics | None, metric: str, bold: bool) -> str:
    """``value {\\tiny $\\pm$ std}``, the value with 3 decimals (bold when best) and the std with 2."""
    if metrics is None or metric not in metrics:
        return EMPTY_CELL
    value = f"{metrics[metric]:.3f}"
    if bold:
        value = f"\\textbf{{{value}}}"
    std = metrics.get(f"{metric}_std")
    return value if std is None else f"{value} {{\\tiny $\\pm$ {std:.2f}}}"
