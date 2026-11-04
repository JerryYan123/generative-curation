#!/usr/bin/env python3
"""
Re-score the controllability (custom) benchmark on a subset of (page, spec)
pairs, defined by removing all pairs that triggered the truncation ladder
for one or more selected extractors.

Sibling to ``analyze_truncation_subset_article.py``. Same semantics:

- Truncation removes a pair from the subset entirely (cannot fairly compare).
- Extraction failures (text="" / errored judge) STAY in the subset and count
  as having a major issue toward both metrics.

Metrics computed per config on the subset:
  cp: % pairs with no major content-preservation gaps
      (i.e. ``content_preservation.num_major == 0 AND error == False``)
  sa: % pairs with no major spec-adherence violations
      (i.e. ``spec_adherence.num_major == 0 AND error == False``)

A config is reported as having no usable data (cp/sa = "" in the CSV) when
none of its result files cover any pair in the subset — e.g. heuristic
extractors that were judged under a single ``baseline`` pseudo-spec rather
than against each of the 11 paper specs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "ctrl_bench"
DEFAULT_TRIAL = "trial0"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_config_results(
    config_dir: Path, trial: str
) -> dict[tuple[str, str], dict]:
    """Return {(spec_name, doc_name): result_dict} for one config's trial."""
    out: dict[tuple[str, str], dict] = {}
    trial_dir = config_dir / trial
    if not trial_dir.is_dir():
        return out
    for spec_dir in trial_dir.iterdir():
        if not spec_dir.is_dir():
            continue
        spec_name = spec_dir.name
        for f in spec_dir.glob("*.json"):
            try:
                with f.open() as fh:
                    out[(spec_name, f.stem)] = json.load(fh)
            except (OSError, json.JSONDecodeError):
                continue
    return out


def truncated_pairs(
    results: dict[tuple[str, str], dict],
) -> set[tuple[str, str]]:
    return {
        key
        for key, r in results.items()
        if r.get("extraction_metadata", {}).get("context_truncated", False)
    }


# ---------------------------------------------------------------------------
# Metric: % of pairs with no major issue
# ---------------------------------------------------------------------------


def has_major_issue(judge_data: dict | None) -> bool:
    """True if the judge errored or reported any major issue."""
    if judge_data is None:
        return True
    if judge_data.get("error", False):
        return True
    return int(judge_data.get("num_major", 0)) > 0


def compute_fallback_cp_from_pseudo_spec(
    results: dict[tuple[str, str], dict],
    pseudo_spec: str,
    n_bootstrap: int = 1000,
    seed: int | None = 42,
) -> dict | None:
    """
    For heuristic extractors judged once per doc under a single pseudo-spec
    (e.g. ``baseline``), compute % of docs with no major content_preservation
    issue plus bootstrap stdev. Returns None if no results exist under that
    pseudo_spec.

    SA is intentionally not computed — heuristic baseline JSONs typically
    only carry a content_preservation judgment.
    """
    docs = [
        r for (spec, _doc), r in results.items() if spec == pseudo_spec
    ]
    if not docs:
        return None
    outcomes = [int(not has_major_issue(r.get("content_preservation"))) for r in docs]
    cp = sum(outcomes) / len(outcomes)
    cp_std, _ = bootstrap_stdev_pair(outcomes, outcomes, n_bootstrap, seed)
    return {
        "cp": cp,
        "cp_std": cp_std,
        "n_docs": len(docs),
        "fails_cp": len(docs) - sum(outcomes),
    }


def compute_metrics_on_subset(
    results: dict[tuple[str, str], dict],
    subset: set[tuple[str, str]],
    n_bootstrap: int = 1000,
    seed: int | None = 42,
) -> dict:
    """
    Compute cp/sa as the fraction of subset pairs with no major issue, plus
    bootstrap stdev (n_bootstrap resamples of the subset).

    Pairs missing from this config's results count as failures, matching
    the article-extr subset analyzer. If coverage is 0 (e.g. heuristic
    extractors with no per-spec coverage), cp/sa are returned as None and
    the fallback path is responsible for filling them in.
    """
    n = len(subset)
    coverage = sum(1 for pair in subset if pair in results)
    if n == 0 or coverage == 0:
        return {
            "cp": None, "cp_std": None,
            "sa": None, "sa_std": None,
            "n_in_subset": n,
            "coverage": coverage,
            "missing": n - coverage,
            "fails_cp": 0,
            "fails_sa": 0,
        }

    # Per-pair binary outcomes: 1 if no major issue, 0 otherwise.
    cp_outcomes: list[int] = []
    sa_outcomes: list[int] = []
    fails_cp = 0
    fails_sa = 0
    for pair in subset:
        r = results.get(pair)
        if r is None:
            cp_outcomes.append(0)
            sa_outcomes.append(0)
            fails_cp += 1
            fails_sa += 1
            continue
        cp_pass = not has_major_issue(r.get("content_preservation"))
        sa_pass = not has_major_issue(r.get("spec_adherence"))
        cp_outcomes.append(int(cp_pass))
        sa_outcomes.append(int(sa_pass))
        if not cp_pass:
            fails_cp += 1
        if not sa_pass:
            fails_sa += 1

    cp = sum(cp_outcomes) / n
    sa = sum(sa_outcomes) / n
    cp_std, sa_std = bootstrap_stdev_pair(cp_outcomes, sa_outcomes, n_bootstrap, seed)

    return {
        "cp": cp, "cp_std": cp_std,
        "sa": sa, "sa_std": sa_std,
        "n_in_subset": n,
        "coverage": coverage,
        "missing": n - coverage,
        "fails_cp": fails_cp,
        "fails_sa": fails_sa,
    }


def bootstrap_stdev_pair(
    a_outcomes: list[int],
    b_outcomes: list[int],
    n_bootstrap: int,
    seed: int | None,
) -> tuple[float, float]:
    """
    Bootstrap stdev of the means of two parallel binary lists, resampling
    indices jointly so the two metrics are based on the same draws (matches
    article-extr methodology).
    """
    if seed is not None:
        random.seed(seed)
    n = len(a_outcomes)
    if n == 0 or n_bootstrap <= 1:
        return (0.0, 0.0)
    a_means: list[float] = []
    b_means: list[float] = []
    for _ in range(n_bootstrap):
        indices = [random.randint(0, n - 1) for _ in range(n)]
        a_means.append(sum(a_outcomes[i] for i in indices) / n)
        b_means.append(sum(b_outcomes[i] for i in indices) / n)
    return (statistics.stdev(a_means), statistics.stdev(b_means))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_subset_id(definer_configs: list[str]) -> str:
    key = "+".join(sorted(definer_configs))
    return "truncation_safe_" + hashlib.sha256(key.encode()).hexdigest()[:8]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Path to results/ctrl_bench/",
    )
    parser.add_argument(
        "--trial",
        default=DEFAULT_TRIAL,
        help="Trial name (default: trial0)",
    )
    parser.add_argument(
        "--define_subset_from",
        action="append",
        required=True,
        metavar="CONFIG",
        help=(
            "Config name whose truncated pairs are removed from the subset. "
            "Repeatable. Pairs truncated by ANY definer are excluded."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output dir. Default: <results_dir>/subsets/<subset_id>/",
    )
    parser.add_argument(
        "--fallback_pseudo_spec",
        default=None,
        metavar="NAME",
        help=(
            "For configs with no coverage on the main (page, spec) subset, "
            "compute a fallback CP from this pseudo-spec name (typically "
            "'baseline' for heuristic extractors). SA is left blank since "
            "heuristic baseline judgments don't include spec_adherence."
        ),
    )
    parser.add_argument(
        "--n_bootstrap",
        type=int,
        default=1000,
        help="Bootstrap resamples for cp/sa stdev (matches article-extr).",
    )
    parser.add_argument(
        "--bootstrap_seed",
        type=int,
        default=42,
        help="Seed for bootstrap sampling (default 42 for reproducibility).",
    )
    args = parser.parse_args()

    if not args.results_dir.exists():
        print(f"ERROR: results_dir not found: {args.results_dir}", file=sys.stderr)
        return 1

    # Load definer configs to define the subset.
    all_truncated: set[tuple[str, str]] = set()
    all_pairs: set[tuple[str, str]] = set()
    definer_diagnostics: dict[str, dict] = {}
    for definer in args.define_subset_from:
        cfg_dir = args.results_dir / definer
        if not cfg_dir.is_dir():
            print(f"ERROR: definer not found: {cfg_dir}", file=sys.stderr)
            return 1
        results = load_config_results(cfg_dir, args.trial)
        if not results:
            print(f"ERROR: no results for definer {definer}", file=sys.stderr)
            return 1
        truncated = truncated_pairs(results)
        all_truncated |= truncated
        all_pairs |= set(results.keys())
        definer_diagnostics[definer] = {
            "n_results": len(results),
            "n_truncated": len(truncated),
        }

    subset = all_pairs - all_truncated
    subset_id = build_subset_id(args.define_subset_from)
    out_dir = args.output_dir or args.results_dir / "subsets" / subset_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compute metrics for every config in results_dir (skipping the subsets
    # holding-pen and the definers themselves are still scored too).
    rows: list[dict] = []
    for cfg_dir in sorted(args.results_dir.iterdir()):
        if not cfg_dir.is_dir() or cfg_dir.name == "subsets":
            continue
        results = load_config_results(cfg_dir, args.trial)
        if not results:
            continue
        m = compute_metrics_on_subset(
            results, subset, n_bootstrap=args.n_bootstrap, seed=args.bootstrap_seed
        )
        cp_str = "" if m["cp"] is None else f"{m['cp']:.6f}"
        cp_std_str = "" if m["cp_std"] is None else f"{m['cp_std']:.6f}"
        sa_str = "" if m["sa"] is None else f"{m['sa']:.6f}"
        sa_std_str = "" if m["sa_std"] is None else f"{m['sa_std']:.6f}"
        cp_source = "subset" if cp_str else ""

        # Fallback: heuristic configs covering 0 pairs in the subset can still
        # report a content_preservation rate from a single pseudo-spec eval.
        if (
            args.fallback_pseudo_spec
            and not cp_str
            and m["coverage"] == 0
        ):
            fb = compute_fallback_cp_from_pseudo_spec(
                results,
                args.fallback_pseudo_spec,
                n_bootstrap=args.n_bootstrap,
                seed=args.bootstrap_seed,
            )
            if fb is not None:
                cp_str = f"{fb['cp']:.6f}"
                cp_std_str = f"{fb['cp_std']:.6f}"
                cp_source = f"fallback:{args.fallback_pseudo_spec}(n={fb['n_docs']})"

        rows.append(
            {
                "extractor_label": cfg_dir.name,
                "n_in_subset": m["n_in_subset"],
                "coverage": m["coverage"],
                "missing": m["missing"],
                "cp": cp_str,
                "cp_std": cp_std_str,
                "sa": sa_str,
                "sa_std": sa_std_str,
                "fails_cp": m["fails_cp"],
                "fails_sa": m["fails_sa"],
                "cp_source": cp_source,
            }
        )

    # Write CSV.
    csv_path = out_dir / "subset_metrics.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "extractor_label",
                "n_in_subset",
                "coverage",
                "missing",
                "cp",
                "cp_std",
                "sa",
                "sa_std",
                "fails_cp",
                "fails_sa",
                "cp_source",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # Write summary JSON.
    summary = {
        "subset_id": subset_id,
        "trial": args.trial,
        "definer_configs": args.define_subset_from,
        "definer_diagnostics": definer_diagnostics,
        "subset_size": len(subset),
        "total_pairs": len(all_pairs),
        "removed_count": len(all_truncated),
        "metric_definitions": {
            "cp": "fraction of subset pairs with no major content_preservation issue (num_major==0 and error==False)",
            "sa": "fraction of subset pairs with no major spec_adherence issue",
            "missing_handling": "pairs missing from this config count as failures unless coverage==0 (then cp/sa are blank)",
        },
    }
    (out_dir / "subset_summary.json").write_text(json.dumps(summary, indent=2))

    # Print human-readable summary.
    print(f"Wrote: {csv_path}")
    print(f"Subset: {len(subset)} / {len(all_pairs)} pairs (removed {len(all_truncated)})")
    print()
    have_data = [r for r in rows if r["cp"] != ""]
    no_data = [r for r in rows if r["cp"] == ""]
    print(f"{'Extractor':<100}  {'CP':>6}  {'SA':>6}  cov  miss")
    for r in sorted(have_data, key=lambda r: -float(r["cp"])):
        sa_disp = f"{float(r['sa']):.3f}" if r["sa"] else "  ---"
        print(
            f"{r['extractor_label']:<100}  {float(r['cp']):.3f}  "
            f"{sa_disp}  {r['coverage']}  {r['missing']}"
        )
    if no_data:
        print()
        print(f"No usable data on subset (skipped):  {len(no_data)} configs")
        for r in no_data[:10]:
            print(f"  - {r['extractor_label']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
