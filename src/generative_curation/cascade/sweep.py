# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Appendix E classifier-sweep tables (``tab:arch-sweep``, ``tab:config-sweep``), generated from cached data.

The paper's tables were typed by hand. Each row here names a planner configuration; its Docs/s/chip and F1 cells
come from the planner series (``singles[id].throughput``, ``singles[id].best.f1``), and the FastText page counts
and WARC-file counts from the training metrics (``split_counts`` and ``config.train_warcs``). The remaining columns
describe the checkpoints and are fixed per row: the model names, the parameter counts as the paper rounds them
(the benchmark JSONs list 149,606,400 / 68,408,320 / 32,031,744 / 16,863,744 / 79,395,840 / 24,506,880 /
14,075,904 / 25,947,392), layers and width from the checkpoint configs, and the training-set sizes of the
encoder runs (10M is 10,002,709 pages and 90M is 88,839,133, the sums of the survivor ``_stats``).
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIDRULE = r"\midrule"
ROWS_MARKER = "%ROWS%"
CPU = "cpu"
NO_VALUE = "---"


@dataclass(frozen=True)
class ArchRow:
    """One ``tab:arch-sweep`` row: a candidate architecture trained on the same 1M HTML pages."""

    model: str
    init: str
    params: str
    layers_width: str
    planner_id: str


@dataclass(frozen=True)
class FastTextConfig:
    """One FastText row of ``tab:config-sweep``; its page and WARC-file counts come from its training metrics."""

    input: str
    metrics: str  # stem of the ``<stem>.metrics.json`` training-metrics file
    planner_id: str


@dataclass(frozen=True)
class EncoderConfig:
    """One encoder row of ``tab:config-sweep``."""

    model: str
    input: str
    pages: str
    context: str
    planner_id: str


ARCH_SWEEP: tuple[tuple[ArchRow, ...], ...] = (
    (
        ArchRow("ModernBERT-base (reference)", "pretrained", "149M", "22 / 768", "bert_lpv11_base_1M"),
        ArchRow("Ettin-68M", "pretrained", "68M", "19 / 512", "sweep_ettin68_1M"),
        ArchRow("Ettin-32M", "pretrained", "32M", "10 / 384", "sweep_ettin32_1M"),
        ArchRow("Ettin-17M", "pretrained", "17M", "7 / 256", "sweep_ettin17_1M"),
        ArchRow("Pruned ModernBERT-base", "pretrained", "79M", "8 / 768", "sweep_pruned8_1M"),
        ArchRow("Funnel hybrid", "partial", "79M", "8 / 768", "sweep_funnelbert_1M"),
        ArchRow("Tiny-4", "scratch", "24M", "4 / 384", "sweep_tiny4_1M"),
        ArchRow("Tiny-2", "scratch", "14M", "2 / 256", "sweep_tiny2_1M"),
        ArchRow("Pooled transformer", "scratch", "25.9M", "4 / 512", "pooled_lpv11_1M_r5"),
    ),
    (ArchRow("FastText (640 WARC files)", NO_VALUE, NO_VALUE, NO_VALUE, "fasttext_lpv11_w640"),),
)

FASTTEXT_CONFIGS: tuple[FastTextConfig, ...] = (
    FastTextConfig("HTML", "body_strip_scale_w80_strat_prep_mc500", "fasttext_lpv11_w80"),
    FastTextConfig("HTML", "body_strip_scale_w160_strat_prep_mc500", "fasttext_lpv11_w160"),
    FastTextConfig("HTML", "body_strip_scale_w256_sub0p58_strat_prep_mc500", "fasttext_lpv11_w256"),
    FastTextConfig("HTML", "body_strip_scale_w640_sub0p22_strat_prep_mc500", "fasttext_lpv11_w640"),
    FastTextConfig("text", "resiliparse_scale_w640_sub0p22_strat_prep_mc500_TEXT", "fasttext_lpv11_text_w640"),
)

ENCODER_CONFIGS: tuple[tuple[EncoderConfig, ...], ...] = (
    (
        EncoderConfig("ModernBERT-base", "HTML", "1M", "8k", "bert_lpv11_base_1M"),
        EncoderConfig("ModernBERT-base", "HTML", "10M", "8k", "bert_lpv11_base_10M"),
        EncoderConfig("ModernBERT-base", "text", "1M", "8k", "text_base_1M"),
        EncoderConfig("ModernBERT-base", "text", "10M", "8k", "text_base_10M"),
        EncoderConfig("ModernBERT-base", "text", "10M", "2k", "text_base_10M_c2048"),
    ),
    (
        EncoderConfig("Ettin-68M", "HTML", "1M", "8k", "sweep_ettin68_1M"),
        EncoderConfig("Ettin-68M", "HTML", "10M", "8k", "bert_lpv11_ettin68_10M"),
        EncoderConfig("Ettin-68M", "text", "1M", "8k", "text_ettin68_1M"),
        EncoderConfig("Ettin-68M", "text", "10M", "8k", "text_ettin68_10M"),
        EncoderConfig("Ettin-68M", "text", "10M", "4k", "text_ettin68_10M_c4096"),
        EncoderConfig("Ettin-68M", "text", "10M", "2k", "text_ettin68_10M_c2048"),
        EncoderConfig("Ettin-68M", "text", "10M", "1k", "text_ettin68_10M_c1024"),
    ),
    (
        EncoderConfig("Pooled transformer", "HTML", "1M", "8k", "pooled_lpv11_1M_r5"),
        EncoderConfig("Pooled transformer", "HTML", "10M", "8k", "pooled_lpv11_10M"),
        EncoderConfig("Pooled transformer", "HTML", "10M, 3 epochs", "8k", "pooled_lpv11_10M_e3"),
        EncoderConfig("Pooled transformer, 62.7M", "HTML", "10M", "8k", "pooled_lpv11_big_10M"),
        EncoderConfig("Pooled transformer", "HTML", "90M", "8k", "pooled_lpv11_90M"),
        EncoderConfig("Pooled transformer", "text", "1M", "8k", "text_pooled_1M"),
        EncoderConfig("Pooled transformer", "text", "10M", "8k", "text_pooled_10M"),
        EncoderConfig("Pooled transformer", "text", "90M", "8k", "text_pooled_90M"),
    ),
)


def load_singles(series: Path) -> dict[str, dict[str, Any]]:
    """The planner's single-classifier configurations, by id."""
    return {single["id"]: single for single in json.loads(series.read_text())["singles"]}


def throughput_cell(device: str, docs_per_second: float) -> str:
    """Docs/s/chip as printed: one decimal per TPU chip, whole documents per CPU core."""
    if device == CPU:
        return f"{docs_per_second:,.0f}".replace(",", "{,}") + " / core"
    return f"{docs_per_second:,.1f}".replace(",", "{,}")


def f1_cell(single: Mapping[str, Any]) -> str:
    return f"{single['best']['f1']:.3f}"


def fasttext_pages_cell(metrics: Mapping[str, Any]) -> str:
    """Training lines after subsampling, in millions, with the number of source WARC files."""
    counts = metrics["split_counts"]["train"]
    lines = counts["useful"] + counts["no_useful"]
    return f"{lines / 1e6:.2f}M ({metrics['config']['train_warcs']} files)"


def latex_row(cells: Sequence[str]) -> str:
    return " & ".join(cells) + r" \\"


def arch_sweep_rows(singles: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The ``tab:arch-sweep`` body: one line per row, ``\\midrule`` between groups."""
    lines: list[str] = []
    for group in ARCH_SWEEP:
        if lines:
            lines.append(MIDRULE)
        for row in group:
            single = singles[row.planner_id]
            measured = (throughput_cell(single["device"], single["throughput"]), f1_cell(single))
            lines.append(latex_row((row.model, row.init, row.params, row.layers_width, *measured)))
    return lines


def config_sweep_rows(singles: Mapping[str, Mapping[str, Any]], metrics_dir: Path) -> list[str]:
    """The ``tab:config-sweep`` body: the FastText group, then one group per encoder family."""
    lines = []
    for config in FASTTEXT_CONFIGS:
        single = singles[config.planner_id]
        metrics = json.loads((metrics_dir / f"{config.metrics}.metrics.json").read_text())
        cells = ("FastText", config.input, fasttext_pages_cell(metrics), NO_VALUE)
        lines.append(latex_row((*cells, throughput_cell(single["device"], single["throughput"]), f1_cell(single))))
    for group in ENCODER_CONFIGS:
        lines.append(MIDRULE)
        for config in group:
            single = singles[config.planner_id]
            cells = (config.model, config.input, config.pages, config.context)
            lines.append(latex_row((*cells, throughput_cell(single["device"], single["throughput"]), f1_cell(single))))
    return lines


def fill_template(template: str, rows: Sequence[str]) -> str:
    """The table block: ``template`` with its single ``%ROWS%`` line replaced by ``rows``."""
    lines = template.split("\n")
    if lines.count(ROWS_MARKER) != 1:
        raise ValueError(f"a table template needs exactly one {ROWS_MARKER!r} line")
    at = lines.index(ROWS_MARKER)
    return "\n".join([*lines[:at], *rows, *lines[at + 1 :]])
