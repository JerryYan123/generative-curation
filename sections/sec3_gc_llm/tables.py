# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 3 and Appendix C tables: ``tab:extraction-benchmark`` and ``tab:guardrails``.

``tab:extraction-benchmark`` is the paper's table block: its hand-written wrapper and caption
(``templates/tab-extraction-benchmark.tex``) around rows generated from the two frozen subset metric CSVs.
``tab:guardrails`` is Appendix C as printed, shipped as is after checking that every row of the table names
a guard the as-run curator switches on in ``GUARDS_V1_1``, the guard set of ``llm_pipeline_v1_1``.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path

from generative_curation.benchmarks.paper_table import (
    load_article_metrics,
    load_custom_metrics,
    printed_values,
    tabular_rows,
)
from generative_curation.curator import asrun

HERE = Path(__file__).parent
CACHE = HERE / "cache"
TEMPLATES = HERE / "templates"
VENDORED = HERE / "vendored"
ARTICLE_CSV = CACHE / "tab1" / "article_extraction" / "truncation_safe_1ea77f0a" / "subset_metrics.csv"
CUSTOM_CSV = CACHE / "tab1" / "ctrl_bench" / "truncation_safe_5817acaf" / "subset_metrics.csv"
ROWS_PLACEHOLDER = "%%GENCUR:rows%%"
PIPELINE_ID = "llm_pipeline_v1_1"


@dataclass(frozen=True)
class GuardrailRow:
    """One row of the guardrails table and the as-run code it describes."""

    check: str  # the row's first cell
    flags: tuple[str, ...]  # ExtractionGuardConfig switches the row's guards sit behind
    hooks: tuple[tuple[str, str], ...]  # (pipeline module, function) pairs that two_stage calls for the row


GUARDRAIL_ROWS = (
    GuardrailRow("View selection", ("view_choice",), (("view_choice", "scripts_carry_content"),)),
    GuardrailRow(
        "Re-extraction",
        ("reroll_guards",),
        (
            ("coverage_guard", "looks_early_stopped"),
            ("code_guard", "code_underextracted"),
            ("tail_guard", "looks_truncated"),
            ("coverage_guard", "better_attempt"),
        ),
    ),
    GuardrailRow(
        "Re-chunking",
        ("summarization_retry",),
        (("summarization_guard", "looks_summarized"), ("summarization_guard", "better_extraction")),
    ),
    GuardrailRow(
        "Span removal",
        ("bloat_prefilter", "merge_clean"),
        (
            ("loop_guard", "truncate_loops"),
            ("bloat_filter", "is_bloat_chunk"),
            ("bloat_filter", "strip_data_lines"),
            ("bloat_filter", "clean_output"),
        ),
    ),
)
# The numbers the table states: "temperature 0.3" (Re-extraction) and "half the chunk size" (Re-chunking).
GUARD_SETTINGS = {"reroll_temperature": 0.3, "half_chunk_divisor": 2}


def extraction_benchmark(out_dir: Path) -> dict[str, float]:
    """Write ``tab-extraction-benchmark.tex`` and return every printed value, keyed ``<row>.<metric>``."""
    article = load_article_metrics(ARTICLE_CSV)
    custom = load_custom_metrics(CUSTOM_CSV)
    template = (TEMPLATES / "tab-extraction-benchmark.tex").read_text(encoding="utf-8")
    if template.count(ROWS_PLACEHOLDER) != 1:
        raise ValueError(f"the template must hold {ROWS_PLACEHOLDER} exactly once")
    block = template.replace(ROWS_PLACEHOLDER, "\n".join(tabular_rows(article, custom)))
    (out_dir / "tab-extraction-benchmark.tex").write_text(block, encoding="utf-8", newline="\n")
    return printed_values(article, custom)


def guardrails(out_dir: Path) -> None:
    """Check the table against the as-run guard set, then write Appendix C as printed."""
    table = VENDORED / "guardrails.tex"
    problems = guardrail_problems(table.read_text(encoding="utf-8"))
    if problems:
        raise ValueError("the guardrails table does not match the as-run curator: " + "; ".join(problems))
    shutil.copyfile(table, out_dir / "guardrails.tex")


def guardrail_problems(table: str) -> list[str]:
    """Rows of ``table`` whose guards are missing from, or switched off in, the as-run ``GUARDS_V1_1``."""
    specs = asrun.module("pipeline_specs")
    two_stage = asrun.module("two_stage")
    guards = specs.GUARDS_V1_1
    defaults = specs.ExtractionGuardConfig()
    problems = []
    if specs.get_pipeline(PIPELINE_ID).guards != guards:
        problems.append(f"{PIPELINE_ID} does not run GUARDS_V1_1")
    for name, value in GUARD_SETTINGS.items():
        if getattr(guards, name) != value:
            problems.append(f"GUARDS_V1_1.{name} is {getattr(guards, name)!r}, the table says {value!r}")
    for row in GUARDRAIL_ROWS:
        if f"\n{row.check} & " not in table:
            problems.append(f"no table row {row.check!r}")
        for flag in row.flags:
            if getattr(guards, flag) is not True or getattr(defaults, flag) is not False:
                problems.append(f"{row.check}: {flag} is not a guard that GUARDS_V1_1 alone switches on")
        for module_name, function in row.hooks:
            hook = getattr(asrun.module(module_name), function, None)
            if not callable(hook) or getattr(two_stage, function, None) is not hook:
                problems.append(f"{row.check}: two_stage does not call {module_name}.{function}")
    return problems
