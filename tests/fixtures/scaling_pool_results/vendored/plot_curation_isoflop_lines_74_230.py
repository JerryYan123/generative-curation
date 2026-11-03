def _budget_key(budget_flops: float) -> int:
    """Stable integer FLOPs key (units of 1e18), robust to JSON float round-trips."""
    return round(budget_flops / 1e18)


# Per-method batch selection at the d512/1.8e19 (157M) cell, which exists at both B64
# and B128 (same budget/tokens/epochs, different optimization). We DROP the non-chosen
# batch so each method contributes one point:
#   - shallow methods (dclm / high_quality / fineweb_cc / resiliparse): keep B64 -- the
#     smaller batch fixes the off-trend optimization artifact the natural B128 point had
#     (B128 sat at/above its 9e18 neighbor for high_quality/fineweb_cc).
#   - deep-epoch methods (nemotron, fineweb_edu): keep B128 -- in the overtrained regime
#     the larger batch is the better / more-stable point (B64 overfits slightly more).
# Keyed by (method_name, hidden_dim, budget//1e18, batch_size) -> DROP.
SUPERSEDED_CELLS: set[tuple[str, int, int, int]] = {
    ("dclm_10k", 512, 18, 128),
    ("high_quality_10k", 512, 18, 128),
    ("fineweb_cc_10k", 512, 18, 128),
    ("resiliparse_10k", 512, 18, 128),
    ("nemotron_10k", 512, 18, 64),
    ("fineweb_edu_10k", 512, 18, 64),
}


def _apply_result_overrides(summaries: list[dict]) -> list[dict]:
    """Drop summaries for cells listed in SUPERSEDED_CELLS (no-op for everything else).

    Plot consumers key cells by (method, hidden, budget) and never read batch, so a
    superseded cell and its replacement would otherwise both plot as points. Removing
    the superseded summary leaves only the replacement.
    """
    kept: list[dict] = []
    for s in summaries:
        plan = s.get("plan", {})
        budget = plan.get("budget_flops")
        key = (
            plan.get("method_name"),
            plan.get("hidden_dim"),
            _budget_key(budget) if budget is not None else None,
            plan.get("batch_size"),
        )
        if key in SUPERSEDED_CELLS:
            logger.info("Dropping superseded cell %s (run=%s)", key, plan.get("run_name"))
            continue
        kept.append(s)
    return kept


def load_summaries(
    results_prefix: str,
    methods: list[str],
    suffix: str,
) -> list[dict]:
    """Load all summary.json files matching the given methods + suffix.

    Supports both gs:// and local paths. For gs://, uses fsspec; for local
    paths (e.g. /tmp/curation_summaries/), uses pathlib directly.
    """
    summaries = []
    if results_prefix.startswith("gs://"):
        fs, prefix = fsspec.core.url_to_fs(results_prefix.rstrip("/"))
        all_files = fs.ls(prefix)
        for fpath in all_files:
            fname = fpath.split("/")[-1]
            if not fname.endswith(".json"):
                continue
            if suffix and f"-{suffix}.json" not in fname:
                continue
            method_match = any(f"curation-{m}-" in fname for m in methods)
            if not method_match:
                continue
            try:
                with fs.open(fpath, "r") as f:
                    summaries.append(json.load(f))
            except Exception as e:
                logger.warning("Failed to read %s: %s", fpath, e)
    else:
        local = Path(results_prefix)
        for fpath in sorted(local.glob("*.json")):
            fname = fpath.name
            if suffix and f"-{suffix}.json" not in fname:
                continue
            method_match = any(f"curation-{m}-" in fname for m in methods)
            if not method_match:
                continue
            try:
                summaries.append(json.loads(fpath.read_text()))
            except Exception as e:
                logger.warning("Failed to read %s: %s", fpath, e)
    summaries = _apply_result_overrides(summaries)
    logger.info("Loaded %d summaries for methods=%s suffix=%s", len(summaries), methods, suffix)
    return summaries


PALOMA_DATASETS = [
    "4chan",
    "c4_100_domains",
    "c4_en",
    "dolma-v1_5",
    "dolma_100_programing_languages",
    "dolma_100_subreddits",
    "falcon-refinedweb",
    "gab",
    "m2d2_s2orc_unsplit",
    "m2d2_wikipedia_unsplit",
    "manosphere_meta_sep",
    "mc4",
    "ptb",
    "redpajama",
    "twitterAAE_HELM_fixed",
    "wikitext_103",
]


def _compute_paloma_macro_loss(eval_metrics: dict) -> float | None:
    """Macro-average loss across the 16 paloma validation datasets."""
    losses = []
    for ds in PALOMA_DATASETS:
        val = eval_metrics.get(f"eval/paloma/{ds}/loss")
        if val is not None:
            losses.append(float(val))
    if not losses:
        return None
    return sum(losses) / len(losses)


# Uncheatable_eval validation datasets (delphi's canonical 7).
UNCHEATABLE_EVAL_DATASETS = [
    "ao3_english",
    "arxiv_computer_science",
    "arxiv_physics",
    "bbc_news",
    "github_cpp",
    "github_python",
    "wikipedia_english",
]


def _compute_uncheatable_macro_loss(eval_metrics: dict) -> float | None:
    """Macro-average loss across the 7 uncheatable_eval validation datasets.

    Prefer the precomputed `eval/uncheatable_eval/macro_loss` if present;
    otherwise fall back to averaging per-dataset losses ourselves so older
    summaries (or any summary missing the precomputed key) still work.
    """
    precomputed = eval_metrics.get("eval/uncheatable_eval/macro_loss")
    if precomputed is not None:
        return float(precomputed)
    losses = []
    for ds in UNCHEATABLE_EVAL_DATASETS:
        val = eval_metrics.get(f"eval/uncheatable_eval/{ds}/loss")
        if val is not None:
            losses.append(float(val))
    if not losses:
        return None
    return sum(losses) / len(losses)

