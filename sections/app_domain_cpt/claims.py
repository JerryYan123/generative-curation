# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of App K (domain-specific continued pretraining).

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``. The scores, gains
and token counts are ``tab:domain_specific``'s, built by this section's ``tables.py`` from the frozen evaluation
results; the URL pools come from the three vendored domain experiments and the math sweep's ``TOP_3`` forums; the
evaluation tasks from the vendored table builder.
"""

import functools
import re
from pathlib import Path

from generative_curation.claims import asrun
from generative_curation.harness import load_entry
from generative_curation.pretraining.asrun import constant
from generative_curation.registry import EntryRef

HERE = Path(__file__).parent
REPO = HERE.parents[1]
TABLES = "sections/app_domain_cpt/tables.py"
VENDORED = HERE / "vendored"
CODE_SPEC = VENDORED / "code_extraction_sft_v3_base.py"
MEDICAL_SPEC = VENDORED / "medical_extraction_sft_v2.py"
MATH_SPEC = VENDORED / "mathhelpforum_extraction_sft_v2.py"
BUILDER = VENDORED / "build_domain_specific_table.py"
SUMMARIES = HERE / "cache" / "tab9" / "may_summaries"
CODE_POOLS = ("_STACKEXCHANGE_URLS", "_LANG_DOC_URLS", "_TUTORIAL_URLS", "_FRAMEWORK_URLS")
MEDICAL_POOLS = ("DOMAIN_SOURCES", "HOST_SOURCES")
# The medical pool's Q&A forums and literature host; the rest are clinical-reference sites.
MEDICAL_FORUMS = (
    "healthboards.com",
    "allnurses.com",
    "medhelp.org",
    "healthunlocked.com",
    "patient.info",
    "forums.studentdoctor.net",
)
MEDICAL_LITERATURE = ("ncbi.nlm.nih.gov",)
SHOTS_RE = re.compile(r"_(\d+)shot$")
DOMAINS = ("code", "math", "medical")
GAP_SIZE = "14b"


def _table(name: str):
    return load_entry(REPO, EntryRef(TABLES, name))


@functools.cache
def _cells() -> dict[str, float]:
    builder = _table("load_builder")()
    cells = _table("builder_cells")(builder)
    rows = _table("may_cells")(cells) + _table("ray_era_cells")(builder)
    return {row.key: row.value for row in rows} | _table("token_values")(builder, cells)


def _url_patterns(path: Path, pools: tuple[str, ...]) -> list[str]:
    """The hosts and domains of the ``UrlPattern`` lists ``pools`` in an experiment file."""
    return [args[0] for pool in pools for args in asrun.constructor_args(path, "UrlPattern", within=pool)]


def _shots(task: str) -> int:
    return int(SHOTS_RE.search(task)[1])


def c66() -> dict[str, float]:
    code = _url_patterns(CODE_SPEC, CODE_POOLS)
    medical = _url_patterns(MEDICAL_SPEC, MEDICAL_POOLS)
    forums = [h for h in medical if h in MEDICAL_FORUMS]
    literature = [h for h in medical if h in MEDICAL_LITERATURE]
    math_forums = constant(asrun.source("math_top3_hp_sweep.py"), "TOP_3")
    val = asrun.keyword_literals(BUILDER, "val_tasks")
    test = [*asrun.keyword_literals(BUILDER, "test_tasks"), constant(BUILDER, "_MATH_TEST_TASKS")]
    tasks = {t for group in (*val, *test) for t in group}
    shots = {
        name: _shots(next(t for t in tasks if t.startswith(name)))
        for name in ("minerva_math", "gsm8k_platinum", "humaneval", "mbpp", "mmlu_clinical", "mmlu_college_medicine")
    }
    [seq_len] = {
        v for spec in (CODE_SPEC, MATH_SPEC, MEDICAL_SPEC) for v in asrun.keyword_literals(spec, "max_seq_len")
    }
    sizes = _table("SIZES")
    math_configs = {
        m[1]
        for p in SUMMARIES.rglob("math-extraction-*-qwen3-8b-base-*.json")
        if (m := re.match(r"math-extraction-(.+)-qwen3-8b", p.name))
    }
    return {
        "code_hosts": len(code),
        "math_forums": len(math_forums),
        "medical_sources": len(medical),
        "medical_forums": len(forums),
        "medical_reference": len(medical) - len(forums) - len(literature),
        "medical_literature": len(literature),
        "minerva_shots": shots["minerva_math"],
        "gsm8k_shots": shots["gsm8k_platinum"],
        "humaneval_shots": shots["humaneval"],
        "mbpp_shots": shots["mbpp"],
        "mmlu_shots": shots["mmlu_clinical"],
        "sizes": len(sizes),
        "size_small_b": float(sizes[0].removesuffix("b")),
        "size_mid_b": float(sizes[1].removesuffix("b")),
        "size_large_b": float(sizes[2].removesuffix("b")),
        "transferred_configs": len(math_configs),
        "seq_len": seq_len,
    }


def c67() -> dict[str, float]:
    cells = _cells()
    sizes = _table("SIZES")
    ahead = sum(cells[f"{d}.{s}.dG"] > cells[f"{d}.{s}.dR"] for d in DOMAINS for s in sizes)
    matches_or_beats = sum(cells[f"{d}.{s}.dG"] >= cells[f"{d}.{s}.dR"] for d in DOMAINS for s in sizes)
    exception = cells["medical.0.6b.dG"] < 0 and cells["medical.0.6b.dR"] < 0
    ratios = [cells[f"tokens.{d}.r"] / cells[f"tokens.{d}.g"] for d in DOMAINS]
    ratios[2] = cells["tokens.medical.r"] * 1e3 / cells["tokens.medical.g"]  # medical R is printed in billions
    return {
        "exceptions": len(DOMAINS) * len(sizes) - ahead,
        "medical_small_both_decrease": float(exception),
        "code_gap_14b": cells[f"code.{GAP_SIZE}.dG"] - cells[f"code.{GAP_SIZE}.dR"],
        "code_base_14b": cells[f"code.{GAP_SIZE}.base"],
        "code_gain_14b": cells[f"code.{GAP_SIZE}.dG"],
        "caption_cells_matched_or_beaten": matches_or_beats,
        "caption_token_ratio_min": min(ratios),
        "caption_token_ratio_max": max(ratios),
        "training_token_ratio_min": min(ratios),
        "training_token_ratio_max": max(ratios),
    }
