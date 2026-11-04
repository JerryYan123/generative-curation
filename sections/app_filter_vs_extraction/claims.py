# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of App I (filtering versus extraction).

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``. The contrasts are
``tab:fx-contrasts``'s (``generative_curation.pretraining.filter_extract``) on the same frozen Olmix-51 and
Uncheatable Eval records, with the appendix's two-sided Wilcoxon signed-rank tests and its path decompositions
over the cells that all three corpora of a path share (``cache/scripts/analyze.py`` and ``decompose.py``).
Corpus sizes come from the curation plan and the grid stores' manifests; mixtures from the as-run mixture files.
"""

import functools
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import stats

from generative_curation.claims import asrun
from generative_curation.metrics.hallucination import Finding, load_findings, share_percent
from generative_curation.pretraining.asrun import constant
from generative_curation.pretraining.filter_extract import (
    ARMS,
    CONTRASTS,
    SIZES,
    contrasts,
    corpus_tokens,
    matched_cells,
)

HERE = Path(__file__).parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
SUITES = {
    "olmix": (CACHE / "records" / "olmix51_records_2026-11-03.json", "olmix51_bpb"),
    "uncheatable": (CACHE / "records" / "uncheatable_records_2026-11-02_clean.json", "uncheatable_macro_bpb"),
}
STORES = CACHE / "claims" / "stores"
NEW_MIXTURES = CACHE / "claims" / "mixtures"
PARENT_MIXTURES = REPO / "sections" / "sec5_pretraining" / "cache" / "claims" / "mixtures"
MIXTURE = "{corpus}_R3e10_k20_olmixexact_lambda0p01.json"
FINDINGS = REPO / "sections" / "sec6_analyses" / "cache" / "tab4" / "page_findings.json"
ASSEMBLED = REPO / "sections" / "sec6_analyses" / "cache" / "tab2" / "sep19_assembled" / "extraction_main_table.md"
STORE = {short: f"{name}_gridv1" for short, name in ARMS.items() if short != "R"}
# Each new corpus re-extracts its parent's documents: (new corpus, parent).
NEW_CORPORA = (("U", "C"), ("F", "L"))
FINDING_ARMS = {"qwen": "Qwen3-8B Distill", "fork": "GC Cascade", "glm": "GLM-5.3"}
MILLION = 1e6
PERCENT = 100


@functools.cache
def _records(suite: str) -> tuple[dict, ...]:
    path, _ = SUITES[suite]
    return tuple(json.loads(path.read_text()))


@functools.cache
def _contrasts(suite: str) -> dict[str, float]:
    return contrasts(_records(suite), SUITES[suite][1])


def _cells(suite: str) -> dict[tuple[int, str], dict[str, float]]:
    return matched_cells(_records(suite), SUITES[suite][1])


def _deltas(suite: str, source: str, target: str, dims: Sequence[int] = tuple(SIZES)) -> np.ndarray:
    cells = _cells(suite)
    keys = sorted(k for k, arms in cells.items() if source in arms and target in arms and k[0] in dims)
    return np.array([cells[k][source] - cells[k][target] for k in keys])


def _wilcoxon_p(suite: str, source: str, target: str) -> float:
    return float(stats.wilcoxon(_deltas(suite, source, target)).pvalue)


def _path(suite: str, start: str, middle: str, end: str, dim: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell steps start -> middle and middle -> end over the cells all three corpora share."""
    cells = _cells(suite)
    keys = [k for k, arms in cells.items() if all(x in arms for x in (start, middle, end)) and dim in (None, k[0])]
    first = np.array([cells[k][start] - cells[k][middle] for k in keys])
    second = np.array([cells[k][middle] - cells[k][end] for k in keys])
    return first, second


def _store(short: str) -> dict:
    return json.loads((STORES / f"{STORE[short]}.artifact.json").read_text())["result"]


def _documents(short: str) -> int:
    return sum(bucket["total_elements"] for bucket in _store(short)["buckets"])


def i1() -> dict[str, float]:
    tokens = corpus_tokens()
    same_weights = 0
    for new, parent in NEW_CORPORA:
        child = json.loads((NEW_MIXTURES / MIXTURE.format(corpus=ARMS[new])).read_text())["weights"]
        source = json.loads((PARENT_MIXTURES / MIXTURE.format(corpus=ARMS[parent])).read_text())["weights"]
        same_weights += child == source
    return {
        "corpora": len(ARMS),
        "resiliparse_tokens_b": tokens["R"],
        "cascade_upstream_tokens_b": tokens["U"],
        "cascade_tokens_b": tokens["C"],
        "llm_fork_tokens_b": tokens["F"],
        "llm_tokens_b": tokens["L"],
        "new_corpora": len(NEW_CORPORA),
        "mixing_cells": min(len(_store(new)["buckets"]) for new, _ in NEW_CORPORA),
        "parent_weights_reused": same_weights,
    }


def i2() -> dict[str, float]:
    cascade, cascade_upstream = _documents("C"), _documents("U")
    llm, llm_fork = _documents("L"), _documents("F")
    return {
        "min_chars": constant(asrun.source("upstream_resiliparse.py"), "MIN_TEXT_CHARS"),
        "cascade_dropped_pct": PERCENT * (cascade - cascade_upstream) / cascade,
        "cascade_docs_m": cascade / MILLION,
        "cascade_upstream_docs_m": cascade_upstream / MILLION,
        "llm_dropped_pct": PERCENT * (llm - llm_fork) / llm,
        "llm_docs_m": llm / MILLION,
        "llm_fork_docs_m": llm_fork / MILLION,
    }


def i3() -> dict[str, float]:
    tokens = corpus_tokens()
    return {
        "cascade_upstream_fewer_pct": PERCENT * (1 - tokens["U"] / tokens["C"]),
        "llm_fork_fewer_pct": PERCENT * (1 - tokens["F"] / tokens["L"]),
    }


def i5() -> dict[str, float]:
    budgets = {dim: {k[1] for k in _cells("olmix") if k[0] == dim} for dim in SIZES}
    upstream_max = {
        dim: max(float(b) for (d, b), arms in _cells("olmix").items() if d == dim and "U" in arms)
        for dim in (1536, 2432)
    }
    [upstream_ceiling] = set(upstream_max.values())
    return {
        "budgets_157m": len(budgets[512]),
        "budgets_998m": len(budgets[1536]),
        "budgets_2p9b": len(budgets[2432]),
        "text_upstream_olmix_max_budget": upstream_ceiling,
        "caption_upstream_olmix_max_budget": upstream_ceiling,
    }


def i6() -> dict[str, float]:
    return {
        f"{suite}.{row.key}.{column}": _contrasts(suite)[f"{row.key}:{column}"]
        for suite in SUITES
        for row in CONTRASTS
        for column in ("all", "wins", "cells")
    }


def i7() -> dict[str, float]:
    olmix = _contrasts("olmix")
    tokens = corpus_tokens()
    return {
        "filter_lowers": olmix["filter:all"],
        "filter_wins": olmix["filter:wins"],
        "filter_p_below_1e-5": float(_wilcoxon_p("olmix", "R", "U") < 1e-5),
        "filtered_tokens_quarters": 4 * tokens["U"] / tokens["R"],
        "filtered_tokens_b": tokens["U"],
        "unfiltered_tokens_b": tokens["R"],
        "extractor_raises": -olmix["extractor:all"],
        "extractor_wins": olmix["extractor:wins"],
        "extractor_cells": olmix["extractor:cells"],
        "extractor_p": _wilcoxon_p("olmix", "U", "C"),
        "llm_extraction_lowers": olmix["llm_extraction:all"],
        "llm_extraction_p": _wilcoxon_p("olmix", "L", "F"),
        "llm_filter_lowers": olmix["llm_filter:all"],
        "llm_filter_wins": olmix["llm_filter:wins"],
        "llm_filter_cells": olmix["llm_filter:cells"],
        "llm_filter_p_below_1e-4": float(_wilcoxon_p("olmix", "F", "C") < 1e-4),
    }


def i8() -> dict[str, float]:
    olmix_filter, olmix_extractor = _path("olmix", "R", "U", "C")
    unch_filter, unch_extractor = _path("uncheatable", "R", "U", "C")
    return {
        "cells": len(olmix_filter),
        "olmix_total": (olmix_filter + olmix_extractor).mean(),
        "olmix_filter_step": olmix_filter.mean(),
        "olmix_extractor_step_raises": -olmix_extractor.mean(),
        "uncheatable_filter_step": unch_filter.mean(),
        "uncheatable_extractor_step_raises": -unch_extractor.mean(),
        "uncheatable_total": (unch_filter + unch_extractor).mean(),
    }


def i9() -> dict[str, float]:
    values: dict[str, float] = {"cells": len(_path("olmix", "L", "F", "C")[0])}
    for dim, size in SIZES.items():
        extraction, filtering = _path("olmix", "L", "F", "C", dim)
        values[f"extraction_step_{size}"] = extraction.mean()
        values[f"gap_{size}"] = (extraction + filtering).mean()
    for suite in SUITES:
        extraction, filtering = _path(suite, "L", "F", "C")
        values[f"{suite}_extraction_share_pct"] = PERCENT * extraction.mean() / (extraction + filtering).mean()
    return values


def i10() -> dict[str, float]:
    olmix, unch = _contrasts("olmix"), _contrasts("uncheatable")
    small = _deltas("olmix", "L", "F", (512,))
    large = _deltas("olmix", "L", "F", (1536, 2432))
    budgets = [float(b) for (d, b), arms in _cells("olmix").items() if d == 512 and "L" in arms and "F" in arms]
    return {
        "fork_raises_157m": -olmix["llm_extraction:157M"],
        "llm_better_157m": int((small < 0).sum()),
        "cells_157m": len(small),
        "fork_lowers_998m": olmix["llm_extraction:998M"],
        "fork_lowers_2p9b": olmix["llm_extraction:2.9B"],
        "fork_better_large": int((large > 0).sum()),
        "cells_large": len(large),
        "budget_range_157m": max(budgets) / min(budgets),
        "uncheatable_fork_lowers_157m": unch["llm_extraction:157M"],
        "uncheatable_fork_lowers_2p9b": unch["llm_extraction:2.9B"],
    }


def i11() -> dict[str, float]:
    values = {}
    for target, label in (("F", "fork"), ("L", "llm")):
        for dim, size in SIZES.items():
            values[f"{label}_beats_resiliparse_{size}"] = _deltas("olmix", "R", target, (dim,)).mean()
    return values


def _assembled_wmb_f1(row: str) -> float:
    for line in ASSEMBLED.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == row:
            return float(cells[1].strip("*").removeprefix("<u>").removesuffix("</u>"))
    raise KeyError(row)


def i12() -> dict[str, float]:
    olmix, unch = _contrasts("olmix"), _contrasts("uncheatable")
    cells = _cells("uncheatable")
    keys = [k for k, arms in cells.items() if "U" in arms and "C" in arms]
    relative = np.mean([(cells[k]["C"] - cells[k]["U"]) / cells[k]["U"] for k in keys])
    tokens = corpus_tokens()
    arms = load_findings(FINDINGS).arms
    major = {k: share_percent(arms[v], Finding.MAJOR) for k, v in FINDING_ARMS.items()}
    minor = {k: share_percent(arms[v], Finding.MINOR) for k, v in FINDING_ARMS.items()}
    spacing = {k: share_percent(arms[v], Finding.WHITESPACE) for k, v in FINDING_ARMS.items()}
    return {
        "wmb_f1_upstream": _assembled_wmb_f1("resiliparse"),
        "wmb_f1_fork": _assembled_wmb_f1("GC Cascade (ours)"),
        "olmix_fork_raises": -olmix["extractor:all"],
        "uncheatable_upstream_better": -unch["extractor:all"],
        "uncheatable_upstream_better_pct": PERCENT * relative,
        "uncheatable_upstream_wins": unch["extractor:cells"] - unch["extractor:wins"],
        "llm_more_tokens_pct": PERCENT * (tokens["L"] / tokens["F"] - 1),
        "llm_tokens_b": tokens["L"],
        "fork_tokens_b": tokens["F"],
        "qwen_major_pct": major["qwen"],
        "qwen_minor_pct": minor["qwen"],
        "fork_major_pct": major["fork"],
        "fork_minor_pct": minor["fork"],
        "fork_spacing_pct": spacing["fork"],
        "qwen_spacing_pct": spacing["qwen"],
        "glm_major_pct": major["glm"],
    }
