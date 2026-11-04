# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of App L (budget-aware specs).

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``. The token
crossovers of ``fig:scaling_pool_results`` come from the as-paper script's own winner shading
(``shade_by_winner``) on the frozen run summaries; the Chinchilla-line readings of ``fig:winner_regions`` from the
V3 script's ``_predict_optionB`` with the frozen fit and from the frozen B=100 bootstrap winners; the fit's
statistics from ``generative_curation.scaling_law.option_b.fit_table``.
"""

import functools
import json
import re
from pathlib import Path

import numpy as np

from generative_curation.curator import asrun as curator
from generative_curation.pretraining.asrun import SWEEPS, marin_modules
from generative_curation.scaling_law import option_b, warc_scaling

HERE = Path(__file__).parent
CACHE = HERE / "cache"
SUMMARIES = CACHE / "fig10" / "summaries_asof_2026-05-26T093310Z"
GOLD_CSV = CACHE / "fit" / "warc_scaling_streamlined.csv"
FIT_PARAMS = CACHE / "fit" / "fit_params_V3.json"
FIT_CACHE = CACHE / "fit" / "optionB__d2be9deaf4535c26.json"
BOOTSTRAP = CACHE / "fit" / "optionB_bootstrap_B100.npz"
FIT_ROWS = CACHE / "fit" / "fit_rows_299.csv"
WARC_MODULE = f"{SWEEPS}.plot_warc_scaling_method_comparison"

BILLION, TRILLION = 1e9, 1e12
CHINCHILLA_TOKENS_PER_PARAM = 20  # the Chinchilla-optimal line the V3 script draws: D = 20 N, C = 6 N D
FULL_CC_WARCS = 7_925_398  # fig:winner_regions' full-Common-Crawl panel (the paper's --warcs)
HQ, MQ, LQ, RESILIPARSE = "high_quality", "med_quality", "low_quality", "resiliparse_dedup"
GC_SPECS = (HQ, MQ, LQ)
GRID = 4000  # points per decade-range of the Chinchilla-line scan
LOG_N_RANGE = (7.8, 13.0)  # the full-CC panel's parameter range (--log-n-ranges)


class _RecordingAxes:
    """Collects the shaded spans ``shade_by_winner`` would draw."""

    def __init__(self):
        self.spans: list[tuple[float, float, str]] = []

    def axvspan(self, start, end, color, **_style):
        self.spans.append((float(start), float(end), color))


@functools.cache
def _fig11_winners() -> tuple[tuple[str, float, float], ...]:
    """(method, first tokens, last tokens) of each shaded band of fig:scaling_pool_results, left to right."""
    n_warcs, hidden = (int(v) for v in warc_scaling.PAPER_ARGS[1::2])
    with marin_modules([warc_scaling._helpers()], [(WARC_MODULE, warc_scaling.SCRIPT)]) as modules:
        script = modules[WARC_MODULE]
        methods = list(script.DEFAULT_METHODS)
        summaries = script.load_summaries(str(SUMMARIES), [f"{m}_{n_warcs}" for m in methods], "")
        metric = script.resolve_metric_key(script.DEFAULT_METRICS[0])
        curves = {}
        for method in methods:
            points = script.collect_points(summaries, method, n_warcs, hidden, metric)
            if points:
                curves[method] = (np.array([p.tokens for p in points]), np.array([p.loss for p in points]))
        palette = {m: script.METHOD_STYLES[m].shade for m in curves}
        axes = _RecordingAxes()
        script.shade_by_winner(axes, curves, palette)
    by_color = {color: method for method, color in palette.items()}
    return tuple((by_color[color], start, end) for start, end, color in axes.spans)


def _band_end(method: str) -> float:
    [end] = [end for m, _, end in _fig11_winners() if m == method]
    return end


def c68() -> dict[str, float]:
    bands = _fig11_winners()
    n_warcs, hidden = (int(v) for v in warc_scaling.PAPER_ARGS[1::2])
    params = json.loads(next(SUMMARIES.glob(f"curation-high_quality_{n_warcs}-*-d{hidden}-*.json")).read_text())
    model = params["model"]["total_trainable_params"]
    chinchilla = CHINCHILLA_TOKENS_PER_PARAM * model
    with marin_modules([warc_scaling._helpers()], [(WARC_MODULE, warc_scaling.SCRIPT)]) as modules:
        strategies = len(modules[WARC_MODULE].DEFAULT_METHODS)
    return {
        "caption_params_m": model / 1e6,
        "caption_warcs": n_warcs,
        "caption_strategies": strategies,
        "caption_hq_until_b": _band_end(HQ) / BILLION,
        "caption_mq_until_b": _band_end(MQ) / BILLION,
        "caption_lq_until_b": _band_end(LQ) / BILLION,
        "caption_resiliparse_last": float(bands[-1][0] == RESILIPARSE),
        "text_gc_until_b": max(_band_end(m) for m in GC_SPECS) / BILLION,
        "text_hq_until_b": _band_end(HQ) / BILLION,
        "text_mq_until_b": _band_end(MQ) / BILLION,
        "text_lq_until_b": _band_end(LQ) / BILLION,
        "text_resiliparse_last": float(bands[-1][0] == RESILIPARSE),
        "lq_end_over_chinchilla": _band_end(LQ) / chinchilla,
        "chinchilla_params_m": model / 1e6,
        "chinchilla_tokens_b": chinchilla / BILLION,
    }


def _chinchilla_winners(log_n: np.ndarray) -> list[str]:
    """The point-estimate fit's best spec at each N on the Chinchilla line, for the full Common Crawl."""
    params = json.loads(FIT_PARAMS.read_text())["per_spec"]
    with marin_modules([], [(option_b.MODULE, option_b.SCRIPT)]) as modules:
        v3 = modules[option_b.MODULE]
        tokens_per_warc = v3.tokens_per_warc(v3.load_gold(GOLD_CSV))
        n = 10.0**log_n
        d = CHINCHILLA_TOKENS_PER_PARAM * n
        losses = [
            v3._predict_optionB(
                tuple(np.float64(x) for x in params[m][option_b.PARAMS_KEY]), n, d, tokens_per_warc[m] * FULL_CC_WARCS
            )
            for m in v3.METHODS_ORDER
        ]
        order = v3.METHODS_ORDER
    return [order[i] for i in np.argmin(np.stack(losses), axis=0)]


def _bootstrap_hq_fraction() -> tuple[np.ndarray, np.ndarray]:
    """(log N, share of resamples preferring HQ) along the Chinchilla line of the full-CC bootstrap grid."""
    npz = np.load(BOOTSTRAP)
    winners = npz[f"winners_W{FULL_CC_WARCS}"]  # (resample, log C, log N)
    log_n, log_c = npz[f"log_N_W{FULL_CC_WARCS}"], npz[f"log_C_W{FULL_CC_WARCS}"]
    with marin_modules([], [(option_b.MODULE, option_b.SCRIPT)]) as modules:
        hq = modules[option_b.MODULE].METHODS_ORDER.index(HQ)
    line = np.log10(6 * CHINCHILLA_TOKENS_PER_PARAM) + 2 * log_n
    rows = np.abs(log_c[:, None] - line[None, :]).argmin(axis=0)
    inside = (line >= log_c[0]) & (line <= log_c[-1])
    fraction = np.array([(winners[:, rows[j], j] == hq).mean() for j in range(len(log_n))])
    return log_n[inside], fraction[inside]


def c69() -> dict[str, float]:
    log_n = np.linspace(*LOG_N_RANGE, GRID)
    winners = _chinchilla_winners(log_n)
    last_hq = next((i for i, w in enumerate(winners) if w != HQ), len(winners)) - 1
    boot_n, boot_hq = _bootstrap_hq_fraction()
    trusted = boot_hq > float(option_b.PAPER_ARGS[option_b.PAPER_ARGS.index("--trust-threshold") + 1])
    through_10b = bool(trusted[boot_n <= 10.0].all())
    return {
        "caption_trust_pct": 100 * float(option_b.PAPER_ARGS[option_b.PAPER_ARGS.index("--trust-threshold") + 1]),
        "caption_resamples": int(np.load(BOOTSTRAP)["n_bootstraps_completed"]),
        "caption_hq_until_t": 10 ** log_n[last_hq] / TRILLION,
        "text_hq_until_t": 10 ** log_n[last_hq] / TRILLION,
        "text_trust_pct": 100 * float(option_b.PAPER_ARGS[option_b.PAPER_ARGS.index("--trust-threshold") + 1]),
        "text_hq_trusted_through_10b": float(through_10b),
    }


def c70() -> dict[str, float]:
    table = option_b.fit_table(GOLD_CSV, FIT_PARAMS)
    fit = json.loads(FIT_CACHE.read_text())
    specs = len([k for k in table if k.startswith("R2/")])
    r2 = [v for k, v in table.items() if k.startswith("R2/")]
    shared, per_spec = len(option_b.SHARED), len(option_b.PER_SPEC)
    return {
        "setup_runs": table["runs"],
        "shared_params": shared,
        "per_spec_params": per_spec,
        "specs": specs,
        "free_params": shared + per_spec * specs,
        "fit_runs": fit["n_rows"],
        "restarts": fit["n_restarts"],
        "rmse": table["rmse"],
        "min_r2_at_least_0p98": float(min(r2) >= 0.98),
        "caption_rmse": table["rmse"],
        "caption_runs": table["runs"],
    }


def c71() -> dict[str, float]:
    with FIT_ROWS.open() as fh:
        header = fh.readline().rstrip("\n").split(",")
        warcs = sorted({int(line.split(",")[header.index("warcs")]) for line in fh if line.strip()})
    specs = curator.extraction_specs()
    hq, mq, lq = specs._HIGH_QUALITY_RULES, specs._MED_QUALITY_RULES, specs._LOW_QUALITY_RULES
    return {
        "specs": len(GC_SPECS),
        "hq_words": int(re.search(r"roughly (\d+) or more words", hq)[1]),
        "mq_sentences": int(re.search(r"fewer than (\d+) complete sentences", mq)[1]),
        "lq_words": int(re.search(r"under ~(\d+) words", lq)[1]),
        **{f"subset_{i}": w for i, w in enumerate(warcs, start=1)},
        "largest_pool": max(warcs),
        **{f"scaled_pool_{i}": w for i, w in enumerate(sorted(warcs, reverse=True)[1:], start=1)},
        "fit_scales": len(warcs),
    }
