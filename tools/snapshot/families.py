# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The bundle families the snapshot tool rebuilds: each one's selection rule, cutoff and output files.

A family returns the files it rebuilt (at their repo paths), extra checks on things that are not files (listings),
and the set of bundle paths it answers for, so ``verify`` can report frozen files it did not reproduce. Cutoffs are
the registry's; every one is also the ``asof`` its files carry in the MANIFEST.
"""

import csv
import gzip
import io
import json
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import wandb
import yaml
from google.cloud import storage

from generative_curation.cache import read_manifest
from generative_curation.pretraining.asrun import constant
from generative_curation.pretraining.domain_bars import rollup_asof, write_rollup
from generative_curation.pretraining.olmo_bpb import olmix51_bpb
from generative_curation.recompute.parity import Check, exact
from tools.snapshot.gcs_asof import (
    GcsObject,
    bundle_time,
    created_by,
    fetch,
    fetch_all,
    get_object,
    list_objects,
    parse_time,
)
from tools.snapshot.wandb_asof import (
    MACRO_BPB,
    NAME_RE,
    api,
    join_tokens,
    pull_wandb_asof,
    run_meta,
    run_record,
    uncheatable_asof,
)

REPO = Path(__file__).resolve().parents[2]
PATCHES = Path(__file__).parent / "patches.yaml"

SEC5 = "sections/sec5_pretraining/cache"
PAPER_ARMS = tuple(
    f"{arm}_10k_mix_olmixexact_lambda0p01"
    for arm in (
        "dclm",
        "nemotron_full",
        "resiliparse",
        "lpv11",
        "lpv11_fastpipe_v2",
        "high_quality",
        "fineweb_cc",
        "fineweb_edu",
    )
)
OLMO_BPB_REGIONS = ("us-central1", "us-east5", "us-central2", "us-east1", "us-west4", "eu-west4")
SUMMARY_BUCKET = "marin-us-central1"
OLMO_BPB = "metadata/olmo_bpb_results/"
SUMMARIES = "metadata/data_curation_10k_natural_results/"
OLMO_BPB_RESULT = re.compile(r"metadata/olmo_bpb_results/[^/]+/results\.json")
SUMMARY_FILE = re.compile(r"metadata/data_curation_10k_natural_results/[^/]+\.json")
SNAPSHOT_CUTOFF = "2026-09-26T10:50:25Z"  # the paper PDF's compile time; covers every §5 artifact's own cutoff

WANDB_PROJECT = "marin-community/marin"
OLMIXEXACT_RUNS = "curation-.*olmixexact.*-expFM_natural-"
UNCHEATABLE_REFRESH = "2026-09-25T08:23:05Z"  # the last --refresh-wandb before Fig 7 (fig:main-results-uncheatable)
META_PULLED = "2026-11-03T09:57:49Z"  # when the bundle pulled olmixexact_runs_meta.json (its MANIFEST local_mtime)
CREATED_AT_PULLED = "2026-11-03T09:33:43Z"  # data_wandb_created_at.json (claims inputs)
LISTING_PULLED = "2026-11-03T09:37:37Z"  # data_gcs_olmo_bpb_results_listing.json
# The 2026-11-02 Fig 7 refresh: the as-run script's --refresh at 17:03:21 PST, whose method list came from the
# working-tree plot_olmixexact_bpb_by_size.py of 2026-11-01 (vendored in the pretraining module).
REFRESH_1102 = "2026-11-03T01:03:21Z"
# Claims C02/C05/C11/C31/C34/C35/C65 (the bundle's build_claims_snapshot.py and running_in_window.py).
CLAIMS_T_OLMIX = "2026-09-25T22:26:09Z"
CLAIMS_T_UNCHEATABLE = "2026-09-25T09:07:07Z"
CLAIMS_WINDOW = ("2026-09-23T09:52:27Z", "2026-09-26T08:31:32Z")
CLAIMS_ARMS = (
    "dclm",
    "nemotron_full",
    "resiliparse",
    "fineweb_cc",
    "fineweb_edu",
    "lpv11",
    "lpv11_fastpipe_v2",
    "high_quality",
)
CLAIMS_DIMS = (512, 1536, 2432)
CLAIMS_EXCLUDED = {"curation-lpv11_fastpipe_v2_10k_mix_olmixexact_lambda0p01-expFM_natural-2e+19-d512-L6-B128"}
REFRESH_1102_METHODS = (
    REPO / "src/generative_curation/pretraining/vendored/worktree_20261101/plot_olmixexact_bpb_by_size.py"
)

MMLU_PREFIX = "metadata/mmlu_target_models/5shot/"
MMLU_REGIONS = ("us-central1", "eu-west4", "us-central2", "us-east1", "us-east5", "us-west4")
ROLLUP = "gs://marin-us-central1/metadata/mmlu_target_models/rollup.csv"
ROLLUP_CUTOFFS = {
    "2026-09-26T10:50:00Z": "rollup_asof_2026-09-26T1050Z.csv.gz",
    "2026-11-02T02:56:00Z": "rollup_asof_2026-11-02T0256Z.csv.gz",
}
# The two frozen rollups were written by different gzip writers, whose headers differ in the OS byte. The 09-26 one
# used GzipFile (255 on every platform). The 11-02 one used domain_bars.write_rollup (gzip.compress -> zlib), which
# writes the zlib build's OS code (19 on macOS, 3 on Linux), so that file is byte-reproducible on macOS only.
GZIPFILE_WRITTEN = {"rollup_asof_2026-09-26T1050Z.csv.gz"}

APPK = "sections/app_budget_aware/cache"
WARC_SCALING_BUCKET = "marin-us-central1"
WARC_SCALING_PREFIX = "metadata/data_curation_warc_scaling_results/"
FIG10_CUTOFF = "2026-05-26T09:33:10Z"  # the Fig 11 (fig:scaling_pool_results) render
FIG10_DIR = "fig10/summaries_asof_2026-05-26T093310Z"
FIG10_POOL = "_100-expWARC_natural-"

# Plain GCS copies (no cutoff): the bundle path's MANIFEST row names the source object and generation.
COPY_PREFIXES = {
    "sections/sec3_gc_llm/cache": ("appB/sft_caches/",),
    "sections/sec4_gc_cascade/cache": (
        "arch_inference/",
        "model_timing/",
        "fasttext_metrics/",
        "survivor_stats/",
        "clf_text_",
    ),
    "sections/sec6_analyses/cache": ("fig6/sources/", "fig6_rerun/sources/"),
}

# The bundle builder's W&B record files: run selection and the keys kept.
SFT_RUN_SUFFIXES = ("193d7b", "bab2de", "d39527")
CLASSIFIER_PROJECT = "marin-community/modernbert-useful"
WANDB_CONFIG_KEYS = re.compile(
    r"(learning_rate|^lr$|num_train_steps|train_batch_size|batch_size|warmup|weight_decay|lr_schedule|max_grad_norm|"
    r"seq_len|max_seq_len|z_loss|seed|initialize_from|tpu|accelerator|device|num_devices|epochs|steps|decay|min_lr|"
    r"hidden|layers|heads|model_type|cache_dir|train_data|data_path|dataset|tokenizer)",
    re.I,
)
WANDB_SUMMARY_KEYS = re.compile(r"^(_step|_runtime|_timestamp|train/loss|eval/.*(loss|f1|acc|precision|recall).*)$")


@dataclass(frozen=True)
class Rebuilt:
    path: str  # relative to the repository root
    data: bytes


@dataclass
class Rebuild:
    family: str
    files: list[Rebuilt]
    covers: Callable[[str], bool]
    checks: list[Check] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class Stores:
    gcs: storage.Client
    wandb_env: Path | None
    _wandb: wandb.Api | None = None

    @property
    def wandb(self) -> wandb.Api:
        if self._wandb is None:
            self._wandb = api(self.wandb_env)
        return self._wandb


def _json(obj: object, indent: int | None) -> bytes:
    return json.dumps(obj, indent=indent).encode()


def _prefixed(*prefixes: str) -> Callable[[str], bool]:
    return lambda path: path.startswith(prefixes)


# ------------------------------------------------------------------------------------------------- §5 snapshot
def paper_arm_objects(client: storage.Client) -> list[GcsObject]:
    """Every live object under the eight paper arms' olmo_bpb and run-summary prefixes (any name, any time)."""
    out = []
    for region in OLMO_BPB_REGIONS:
        for arm in PAPER_ARMS:
            out += list_objects(client, f"marin-{region}", f"{OLMO_BPB}curation-{arm}-expFM_natural-")
    for arm in PAPER_ARMS:
        out += list_objects(client, SUMMARY_BUCKET, f"{SUMMARIES}curation-{arm}-expFM_natural-")
    return out


def snapshot_path(obj: GcsObject) -> str:
    kind = "olmo_bpb_results" if obj.name.startswith(OLMO_BPB) else "run_summaries"
    return f"{SEC5}/paper_snapshot/{kind}/{obj.bucket}/{obj.name.split('/', 2)[2]}"


def listing_key(row: list[str]) -> tuple[str, ...]:
    """The fields of a listing row that only a rewrite changes (not ``updated`` or the storage class)."""
    bucket, name, size, generation, _, created, *_ = row
    return bucket, name, size, generation, parse_time(created).isoformat()


def paper_snapshot(stores: Stores) -> Rebuild:
    """``paper_snapshot/{olmo_bpb_results,run_summaries}``: results.json and run summaries of the paper arms, as of
    the paper's compile time."""
    cutoff = parse_time(SNAPSHOT_CUTOFF)
    live = paper_arm_objects(stores.gcs)
    keep = [o for o in created_by(live, cutoff) if OLMO_BPB_RESULT.fullmatch(o.name) or SUMMARY_FILE.fullmatch(o.name)]
    files = [Rebuilt(snapshot_path(o), data) for o, data in zip(keep, fetch_all(stores.gcs, keep), strict=True)]
    frozen_listing = REPO / SEC5 / "paper_snapshot" / "gcs_listing.tsv"
    with frozen_listing.open() as fh:
        rows = [r for r in csv.reader(fh, delimiter="\t")][1:]
    frozen = {listing_key(r) for r in rows if r[9] != "soft" and parse_time(r[5]) <= cutoff}
    fresh = {listing_key(o.listing_row()) for o in created_by(live, cutoff)}
    checks = [
        exact(
            f"gcs_listing.tsv: objects created <= {SNAPSHOT_CUTOFF} (as a set)",
            {"only_live": sorted(fresh - frozen), "only_frozen": sorted(frozen - fresh), "n": len(fresh)},
            {"only_live": [], "only_frozen": [], "n": len(frozen)},
        )
    ]
    covers = _prefixed(f"{SEC5}/paper_snapshot/olmo_bpb_results/", f"{SEC5}/paper_snapshot/run_summaries/")
    return Rebuild("sec5_paper_snapshot", files, covers, checks)


# ------------------------------------------------------------------------------------------------- §5 W&B
def summaries_for(client: storage.Client, stems: set[str]) -> tuple[dict[str, dict], dict[str, str]]:
    """Today's run summary of each paper-arm stem (the token join reads the live object) and its creation time.

    Only the eight paper arms' summaries join, as in the bundle's reconstruction; other olmixexact arms in W&B
    (e.g. ``lpv11_fastpipe_v1``) have no summary to join and drop out of the cache.
    """
    objects = [o for arm in PAPER_ARMS for o in list_objects(client, SUMMARY_BUCKET, f"{SUMMARIES}curation-{arm}-")]
    by_stem = {
        o.name.removeprefix(SUMMARIES).removesuffix(".json"): o for o in objects if SUMMARY_FILE.fullmatch(o.name)
    }
    wanted = [by_stem[s] for s in sorted(stems) if s in by_stem]
    data = fetch_all(client, wanted)
    stem = lambda o: o.name.removeprefix(SUMMARIES).removesuffix(".json")  # noqa: E731
    summaries = {stem(o): json.loads(d) for o, d in zip(wanted, data, strict=True)}
    created = {stem(o): o.time_created.isoformat()[:19] for o in wanted}
    return summaries, created


def wandb_uncheatable(stores: Stores) -> Rebuild:
    """``paper_snapshot/wandb``: the run metadata pull and the Uncheatable cache as of the Fig 7 refresh."""
    meta = run_meta(stores.wandb, WANDB_PROJECT, OLMIXEXACT_RUNS)
    stems = {m.group("stem") for r in meta if (m := NAME_RE.match(r["name"]))}
    summaries, created = summaries_for(stores.gcs, stems)
    cache = uncheatable_asof(meta, summaries, created, parse_time(UNCHEATABLE_REFRESH))
    pulled = parse_time(META_PULLED)
    meta_then = [r for r in meta if parse_time(r["created_at"]) <= pulled]
    base = f"{SEC5}/paper_snapshot/wandb"
    files = [
        Rebuilt(f"{base}/uncheatable_cache_asof_2026-09-25T082305Z.json", _json(cache, 1)),
        Rebuilt(f"{base}/olmixexact_runs_meta.json", _json(meta_then, 1)),
    ]
    created_then = [
        {k: r[k] for k in ("name", "id", "created_at", "state", "heartbeat_at")}
        for r in meta
        if parse_time(r["created_at"]) <= parse_time(CREATED_AT_PULLED)
    ]
    files.append(Rebuilt(f"{SEC5}/paper_snapshot/claims/data_wandb_created_at.json", _json(created_then, 0)))
    notes = [f"{len(meta)} W&B runs today; {len(meta_then)} created by {META_PULLED}"]
    covers = _prefixed(f"{base}/", f"{SEC5}/paper_snapshot/claims/data_wandb_created_at.json")
    return Rebuild("sec5_wandb", files, covers, notes=notes)


def wandb_refresh_1102(stores: Stores) -> Rebuild:
    """``wandb/uncheatable_cache_2026-11-02.json``: the as-run ``_pull_wandb`` + ``_join_tokens`` as of the refresh;
    a summary joins only if it existed then."""
    refresh = parse_time(REFRESH_1102)
    methods = set(constant(REFRESH_1102_METHODS, "METHOD_DISPLAY"))
    meta = run_meta(stores.wandb, WANDB_PROJECT, OLMIXEXACT_RUNS)
    rows = pull_wandb_asof(meta, methods, refresh)
    objects = [
        o for o in list_objects(stores.gcs, SUMMARY_BUCKET, f"{SUMMARIES}curation-") if SUMMARY_FILE.fullmatch(o.name)
    ]
    by_stem = {o.name.removeprefix(SUMMARIES).removesuffix(".json"): o for o in created_by(objects, refresh)}
    wanted = [by_stem[r["stem"]] for r in rows if r["stem"] in by_stem]
    summaries = {
        o.name.removeprefix(SUMMARIES).removesuffix(".json"): json.loads(d)
        for o, d in zip(wanted, fetch_all(stores.gcs, wanted), strict=True)
    }
    path = f"{SEC5}/wandb/uncheatable_cache_2026-11-02.json"
    return Rebuild("sec5_wandb_refresh_1102", [Rebuilt(path, _json(join_tokens(rows, summaries), 0))], _prefixed(path))


def claims_arm(stem: str) -> str | None:
    """The paper arm of a claim stem, or None if the claims leave it out (other arms, sizes, budgets > 9e20)."""
    m = NAME_RE.match(stem)
    if not m or stem in CLAIMS_EXCLUDED or int(m["dim"]) not in CLAIMS_DIMS or float(m["budget"]) > 9e20:
        return None
    arm = m["method"].split("_10k_mix")[0]
    return arm if arm in CLAIMS_ARMS and m["method"] == f"{arm}_10k_mix_olmixexact_lambda0p01" else None


def window_runs(created_at: list[dict]) -> list[str]:
    """``running_in_window.py``: claim-arm runs that existed and were still beating inside the claims window."""
    lo, hi = CLAIMS_WINDOW
    return [
        r["name"]
        for r in created_at
        if (m := NAME_RE.match(r["name"]))
        and claims_arm(m["stem"])
        and r["created_at"] < hi
        and (r["heartbeat_at"] or "9") > lo
    ]


def claims_uncheatable(created_at: list[dict], hist: dict, cache: list[dict], refresh: datetime) -> list[dict]:
    """``build_claims_snapshot.py``'s Uncheatable cells: per stem, the run W&B would have served at ``refresh``
    (prefer the unsuffixed run, then the furthest step); a run still training then has no summary to join and
    drops; a finished run's value is its cached final macro BPB."""
    t = refresh.timestamp()
    by_cache = {r["stem"]: r["macro_bpb"] for r in cache}
    by_stem: dict[str, list[dict]] = {}
    for r in created_at:
        m = NAME_RE.match(r["name"])
        if m and claims_arm(m["stem"]):
            by_stem.setdefault(m["stem"], []).append(r)
    cells = []
    for stem, runs in sorted(by_stem.items()):
        best = None
        for r in runs:
            if parse_time(r["created_at"]).timestamp() > t:
                continue
            if r["name"] in hist:
                points = [(st, tt, v) for st, tt, v in hist[r["name"]]["history"] if v is not None and tt <= t]
                if not points:
                    continue
                step, _, value = max(points, key=lambda x: x[1])
                if step != max(x[0] for x in hist[r["name"]]["history"]):
                    continue
                how = (
                    "final" if parse_time(r["heartbeat_at"]).timestamp() <= t else f"final-step@{step}(heartbeat later)"
                )
            else:
                if parse_time(r["heartbeat_at"]).timestamp() > t:
                    raise ValueError(f"{r['name']} was running at {refresh} and has no history")
                value, step, how = by_cache[stem], 10**9, "final"
            rank = (0 if r["name"] != stem else 1, step)
            if best is None or rank > best[0]:
                best = (rank, value, r["name"], how)
        if best:
            m = NAME_RE.match(stem)
            cells.append(
                {
                    "suite": "uncheatable_macro_bpb",
                    "arm": claims_arm(stem),
                    "dim": int(m["dim"]),
                    "budget": m["budget"],
                    "value": best[1],
                    "stem": stem,
                    "source": f"wandb run {best[2]} ({best[3]}) as of {CLAIMS_T_UNCHEATABLE}",
                }
            )
    return cells


def claims_snapshot(stores: Stores, out_dir: Path) -> Rebuild:
    """``paper_snapshot/claims``: the W&B window histories (bytes) and the claim cells (values; the Olmix cells'
    order came from a local points cache, so they compare as a set). Reads the files the other §5 families wrote
    under ``out_dir``."""
    base = out_dir / SEC5 / "paper_snapshot"
    created_at = json.loads((base / "claims/data_wandb_created_at.json").read_text())
    names = set(window_runs(created_at))
    hist = {}
    for r0 in created_at:
        if r0["name"] not in names:
            continue
        r = stores.wandb.run(f"{WANDB_PROJECT}/{r0['id']}")
        rows = r.scan_history(keys=["_step", "_timestamp", MACRO_BPB], page_size=1000)
        hist[r0["name"]] = {
            "id": r0["id"],
            "created_at": r0["created_at"],
            "summary_macro_bpb": r.summary.get(MACRO_BPB),
            "summary_step": r.summary.get("_step"),
            "history": [[x.get("_step"), x.get("_timestamp"), x.get(MACRO_BPB)] for x in rows],
        }
    hist_path = f"{SEC5}/paper_snapshot/claims/data_wandb_window_hist.json"
    cache = json.loads((out_dir / SEC5 / "wandb/uncheatable_cache_2026-11-02.json").read_text())
    unch = claims_uncheatable(created_at, hist, cache, parse_time(CLAIMS_T_UNCHEATABLE))
    listing = json.loads((base / "claims/data_gcs_olmo_bpb_results_listing.json").read_text())
    first: dict[str, str] = {}
    for o in listing:
        stem = o["path"].rstrip("/").rsplit("/", 2)[-2]
        first[stem] = min(first.get(stem, "9"), o["timeCreated"])
    olmix = {}
    for stem, created in sorted(first.items()):
        if not claims_arm(stem) or created > CLAIMS_T_OLMIX:
            continue
        values = {
            olmix51_bpb(json.loads(p.read_text())) for p in (base / "olmo_bpb_results").glob(f"*/{stem}/results.json")
        }
        m = NAME_RE.match(stem)
        olmix[stem] = {
            "suite": "olmix51_bpb",
            "arm": claims_arm(stem),
            "dim": int(m["dim"]),
            "budget": m["budget"],
            "value": values.pop() if len(values) == 1 else sorted(values, key=str),
            "stem": stem,
            "source": f"gcs results.json timeCreated {created}",
        }
    frozen = json.loads((REPO / SEC5 / "paper_snapshot/claims/claims_pretraining_snapshot.json").read_text())
    frozen_olmix = {c["stem"]: c for c in frozen["cells"] if c["suite"] == "olmix51_bpb"}
    checks = [
        exact(
            "claims snapshot: Uncheatable cells (ordered)",
            unch,
            [c for c in frozen["cells"] if c["suite"] == "uncheatable_macro_bpb"],
        ),
        exact("claims snapshot: Olmix stems", sorted(olmix), sorted(frozen_olmix)),
        exact(
            "claims snapshot: Olmix cells (by stem)",
            {s: olmix[s] for s in sorted(olmix)},
            {s: frozen_olmix[s] for s in sorted(frozen_olmix)},
        ),
        exact(
            "claims snapshot: header",
            [frozen["T_olmix"], frozen["T_uncheatable"], frozen["excluded"]],
            [CLAIMS_T_OLMIX, CLAIMS_T_UNCHEATABLE, sorted(CLAIMS_EXCLUDED)],
        ),
    ]
    return Rebuild("sec5_claims_snapshot", [Rebuilt(hist_path, _json(hist, 0))], _prefixed(hist_path), checks)


def olmo_bpb_listing(stores: Stores) -> Rebuild:
    """``paper_snapshot/claims/data_gcs_olmo_bpb_results_listing.json``: olmixexact results.json metadata."""
    pattern = re.compile(r"metadata/olmo_bpb_results/curation-[^/]*olmixexact[^/]*/results\.json")
    pulled = parse_time(LISTING_PULLED)
    rows = []
    for region in OLMO_BPB_REGIONS:
        objects = [
            o for o in list_objects(stores.gcs, f"marin-{region}", f"{OLMO_BPB}curation-") if pattern.fullmatch(o.name)
        ]
        for o in sorted(created_by(objects, pulled), key=lambda o: o.name):
            rows.append(
                {
                    "region": region,
                    "path": f"{o.bucket}/{o.name}",
                    "size": o.size,
                    "md5": o.md5,
                    "timeCreated": bundle_time(o.time_created),
                    "updated": bundle_time(o.updated),
                    "generation": str(o.generation),
                }
            )
    path = f"{SEC5}/paper_snapshot/claims/data_gcs_olmo_bpb_results_listing.json"
    return Rebuild("sec5_olmo_bpb_listing", [Rebuilt(path, _json(rows, 0))], _prefixed(path))


# ------------------------------------------------------------------------------------------------- §5 MMLU
def mmlu_listing(client: storage.Client) -> list[list[str]]:
    return [o.listing_row() for region in MMLU_REGIONS for o in list_objects(client, f"marin-{region}", MMLU_PREFIX)]


def gzipfile_csv(rows) -> bytes:
    """CSV rows gzipped as the bundle builder wrote them (GzipFile: no name, mtime 0, level 9)."""
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9, filename="") as gz:
        gz.write(text.getvalue().encode())
    return buf.getvalue()


def mmlu_rollup(stores: Stores) -> Rebuild:
    """``mmlu/rollup_asof_*.csv.gz``: today's rollup rows of runs whose per-run results.json existed at the cutoff."""
    rollup = fetch(stores.gcs, get_object(stores.gcs, ROLLUP)).decode()
    listing = mmlu_listing(stores.gcs)
    files = []
    with tempfile.TemporaryDirectory(prefix="gencur-snapshot-") as tmp:
        for cutoff, name in ROLLUP_CUTOFFS.items():
            rows = rollup_asof(csv.reader(io.StringIO(rollup)), listing, parse_time(cutoff).isoformat())
            if name in GZIPFILE_WRITTEN:
                files.append(Rebuilt(f"{SEC5}/mmlu/{name}", gzipfile_csv(rows)))
                continue
            target = Path(tmp) / name
            write_rollup(rows, target)
            files.append(Rebuilt(f"{SEC5}/mmlu/{name}", target.read_bytes()))
    return Rebuild("sec5_mmlu_rollup", files, _prefixed(f"{SEC5}/mmlu/rollup_asof_"))


# ------------------------------------------------------------------------------------------------- App L Fig 11
def load_patches(family: str) -> list[dict]:
    return [p for p in yaml.safe_load(PATCHES.read_text())["patches"] if p["family"] == family]


def jsonl_value(text: str, row: dict, key: str) -> object:
    """``key`` of the JSONL rows that match every ``row`` field; resumed runs log a step more than once, so several
    rows may match, but they must agree."""
    hits = [r for r in map(json.loads, text.splitlines()) if all(r.get(k) == v for k, v in row.items())]
    values = {json.dumps(r[key]) for r in hits}
    if len(values) != 1:
        raise ValueError(f"rows matching {row} give {sorted(values)}")
    return json.loads(values.pop())


def evidence_value(client: storage.Client, evidence: dict) -> object:
    text = fetch(client, get_object(client, evidence["object"])).decode()
    return jsonl_value(text, evidence["row"], evidence["key"])


def apply_patch(data: bytes, field_path: str, value: object) -> bytes:
    """Set the dotted ``field_path`` (first dot = top-level key) and re-serialize compactly, as ``patch_hq3e19.py``."""
    doc = json.loads(data)
    top, _, inner = field_path.partition(".")
    doc[top][inner] = value
    return json.dumps(doc).encode()


def appk_fig10(stores: Stores) -> Rebuild:
    """``fig10/``: the 100-WARC run summaries as of the Fig 11 render, plus the patched HQ 3e19 cell."""
    cutoff = parse_time(FIG10_CUTOFF)
    pool = [
        o
        for o in list_objects(stores.gcs, WARC_SCALING_BUCKET, WARC_SCALING_PREFIX)
        if FIG10_POOL in o.name.rsplit("/", 1)[-1]
    ]
    keep = created_by(pool, cutoff)
    files = [
        Rebuilt(f"{APPK}/{FIG10_DIR}/{o.name.rsplit('/', 1)[-1]}", d)
        for o, d in zip(keep, fetch_all(stores.gcs, keep), strict=True)
    ]
    checks, record = [], []
    for p in load_patches("appk_fig10"):
        checks.append(
            exact(f"patch evidence {p['evidence']['text']}", evidence_value(stores.gcs, p["evidence"]), p["value"])
        )
        source = fetch(stores.gcs, get_object(stores.gcs, p["object"]))
        files.append(Rebuilt(f"{APPK}/{p['file']}", apply_patch(source, p["field"], p["value"])))
        record.append(
            {
                "file": p["file"],
                "field": p["field"],
                "value": p["value"],
                "evidence": p["evidence"]["text"],
                "why": p["why"],
            }
        )
    files.append(Rebuilt(f"{APPK}/fig10/patches.json", json.dumps({"patches": record}, indent=1).encode() + b"\n"))
    return Rebuild("appk_fig10", files, _prefixed(f"{APPK}/fig10/"), checks)


# ------------------------------------------------------------------------------------------------- plain copies
def gcs_copies(stores: Stores) -> Rebuild:
    """GCS objects frozen as byte copies (no cutoff): fetch each MANIFEST source at its recorded generation."""
    files, checks, prefixes = [], [], []
    for base, wanted in COPY_PREFIXES.items():
        prefixes += [f"{base}/{w}" for w in wanted]
        for entry in read_manifest(REPO / base / "MANIFEST.tsv"):
            if not entry.path.startswith(wanted):
                continue
            live = get_object(stores.gcs, entry.source_uri)
            checks.append(exact(f"{base}/{entry.path}: live generation", str(live.generation), entry.gcs_generation))
            files.append(Rebuilt(f"{base}/{entry.path}", fetch(stores.gcs, live)))
    return Rebuild("gcs_copies", files, _prefixed(*prefixes), checks)


def wandb_records(stores: Stores) -> Rebuild:
    """The bundle's W&B run records: the three SFT runs (App B) and the 25 classifier runs (App E)."""

    def record_file(project: str, runs: list) -> bytes:
        recs = [run_record(r, WANDB_CONFIG_KEYS, WANDB_SUMMARY_KEYS) for r in runs]
        return (json.dumps({"project": project, "runs": recs}, indent=1, sort_keys=True, default=str) + "\n").encode()

    sft = []
    for suffix in SFT_RUN_SUFFIXES:
        found = list(stores.wandb.runs(WANDB_PROJECT, filters={"name": {"$regex": f"rephraser.*{suffix}$"}}))
        if len(found) != 1:
            raise ValueError(f"expected one W&B run ending {suffix}, got {[r.name for r in found]}")
        sft += found
    classifiers = sorted(
        (r for r in stores.wandb.runs(CLASSIFIER_PROJECT) if r.name.startswith("mb-clf-lpv11")),
        key=lambda r: "/".join(r.path),
    )
    files = [
        Rebuilt("sections/sec3_gc_llm/cache/appB/wandb_sft_runs.json", record_file(WANDB_PROJECT, sft)),
        Rebuilt(
            "sections/sec4_gc_cascade/cache/wandb/classifier_runs.json", record_file(CLASSIFIER_PROJECT, classifiers)
        ),
    ]
    covers = _prefixed(
        "sections/sec3_gc_llm/cache/appB/wandb_sft_runs.json",
        "sections/sec4_gc_cascade/cache/wandb/classifier_runs.json",
    )
    return Rebuild("wandb_records", files, covers)


FAMILIES: dict[str, Callable[[Stores], Rebuild]] = {
    "sec5_paper_snapshot": paper_snapshot,
    "sec5_wandb": wandb_uncheatable,
    "sec5_wandb_refresh_1102": wandb_refresh_1102,
    "sec5_olmo_bpb_listing": olmo_bpb_listing,
    "sec5_mmlu_rollup": mmlu_rollup,
    "appk_fig10": appk_fig10,
    "gcs_copies": gcs_copies,
    "wandb_records": wandb_records,
}


def cutoff_checks() -> list[Check]:
    """The tool's cutoffs equal the ``asof`` that the frozen files carry in their MANIFEST rows."""
    sec5 = read_manifest(REPO / SEC5 / "MANIFEST.tsv")
    appk = read_manifest(REPO / APPK / "MANIFEST.tsv")

    def asof(entries: list, prefix: str) -> list[str]:
        return sorted({e.asof for e in entries if e.path.startswith(prefix)})

    return [
        exact("cutoff paper_snapshot", [SNAPSHOT_CUTOFF], asof(sec5, "paper_snapshot/olmo_bpb_results/")),
        exact(
            "cutoff W&B Uncheatable", [UNCHEATABLE_REFRESH], asof(sec5, "paper_snapshot/wandb/uncheatable_cache_asof")
        ),
        *[exact(f"cutoff {name}", [c], asof(sec5, f"mmlu/{name}")) for c, name in ROLLUP_CUTOFFS.items()],
        exact("cutoff fig10", [FIG10_CUTOFF], asof(appk, FIG10_DIR)),
    ]
