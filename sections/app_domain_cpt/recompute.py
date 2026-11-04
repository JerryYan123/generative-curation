# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 for ``tab:domain_specific``: re-collect the cached evaluation files from GCS and rebuild the cells.

Every file under ``cache/tab9/`` is a copy of one GCS object (``MANIFEST.tsv`` names it). The 33 medical
``results.json`` objects (about 17 MB each, mostly per-sample outputs) are cached trimmed to the scalar metrics of
``results``, the only part the table builder reads; their MANIFEST row keeps the original's size and md5.

    # 1. locally, object metadata only: the live md5 (generation, timeCreated) of every source vs the cache
    python sections/app_domain_cpt/recompute.py tab11-metadata
    # 2. Iris CPU job in us-east5 (where the medical objects live): download every source, trim, hash, rebuild
    python sections/app_domain_cpt/recompute.py tab11-job --dest gs://marin-us-east5/tmp/ttl=14d/gencur_repro/<you>/tab11-recollect
    # 3. locally, with the job's outputs copied to JOB_DIR: compare hashes and cells with the cache
    python sections/app_domain_cpt/recompute.py tab11-recollect --job-dir JOB_DIR

Steps 1 and 3 write ``tab11_metadata.json`` and ``tab11_recollect.json`` (``generative_curation.recompute.parity``).
"""

import argparse
import base64
import csv
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from generative_curation.cache import CacheEntry, read_manifest, sha256_file
from generative_curation.recompute.parity import FamilyResult, exact, write_result

HERE = Path(__file__).parent
CACHE = HERE / "cache"
MANIFEST = CACHE / "MANIFEST.tsv"
TABLES = HERE / "tables.py"
TABLES_MODULE = "gencur_app_domain_cpt_tables_recollect"
LABELS = ["tab:domain_specific"]
DEFAULT_OUT = HERE.parents[1] / ".cache" / "recompute" / "results"
TRIMMED_MD5 = re.compile(r"the object \((\d+) B, md5 ([0-9a-f]{32})\)")
TRIM_MIN_BYTES = 1_000_000  # the cache rule: only the large levanter results.json were trimmed
FETCH_THREADS = 4
RECOLLECTED_TSV = "recollected.tsv"
CELLS_JSON = "cells.json"
TRIMMED_DIR = "trimmed"


def trim_results(data: bytes) -> bytes:
    """Keep the scalar metrics of ``results`` (the cache builder's rule, byte for byte)."""
    full = json.loads(data)
    trimmed = {
        "results": {
            task: {k: v for k, v in entry.items() if not isinstance(v, (list, dict))}
            for task, entry in full["results"].items()
        }
    }
    return (json.dumps(trimmed, indent=1) + "\n").encode()


def is_trimmed(entry: CacheEntry) -> bool:
    return TRIMMED_MD5.search(entry.tool) is not None


def original_md5(entry: CacheEntry) -> str:
    """The md5 (hex) of the GCS object a cache file was copied from: the file's own, or the trimmed original's."""
    m = TRIMMED_MD5.search(entry.tool)
    if m:
        return m.group(2)
    return hashlib.md5((CACHE / entry.path).read_bytes()).hexdigest()


def gcs_entries() -> list[CacheEntry]:
    return [e for e in read_manifest(MANIFEST) if e.source_uri.startswith("gs://")]


def split_uri(uri: str) -> tuple[str, str]:
    bucket, _, name = uri.removeprefix("gs://").partition("/")
    return bucket, name


def md5_hex(b64: str) -> str:
    return base64.b64decode(b64).hex()


def iso_ms(t) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def live_blob(client, uri: str):
    bucket, name = split_uri(uri)
    blob = client.bucket(bucket).get_blob(name)
    if blob is None:
        raise FileNotFoundError(uri)
    return blob


def tab11_metadata(out: Path) -> FamilyResult:
    """Live object metadata (no data reads) against every cached copy."""
    from google.cloud import storage  # noqa: PLC0415 - GCS steps only; the comparison needs no cloud client

    client = storage.Client()
    entries = gcs_entries()
    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        blobs = list(pool.map(lambda e: live_blob(client, e.source_uri), entries))
    result = FamilyResult(
        family="tab11_metadata",
        labels=LABELS,
        inputs={"manifest": f"{MANIFEST.relative_to(HERE.parents[1])} sha256 {sha256_file(MANIFEST)}"},
        notes="object metadata only: md5 of the live object vs the cached copy (or the trimmed original's recorded "
        "md5), plus generation and timeCreated vs the MANIFEST row",
    )
    for entry, blob in zip(entries, blobs, strict=True):
        live = (md5_hex(blob.md5_hash), str(blob.generation), iso_ms(blob.time_created))
        cached = (original_md5(entry), entry.gcs_generation, entry.gcs_time_created)
        result.checks.append(exact(entry.path, list(live), list(cached)))
    write_result(result, out)
    return result


def tab11_job(dest: str, workdir: Path) -> None:
    """Download every source into a tree laid out like ``cache/``, trim, hash, rebuild the cells, upload."""
    from google.cloud import storage  # noqa: PLC0415 - GCS steps only; the comparison needs no cloud client

    client = storage.Client()
    entries = gcs_entries()
    tree = workdir / "tree"

    def fetch(entry: CacheEntry) -> tuple[str, str, int, str, str]:
        blob = live_blob(client, entry.source_uri)
        data = blob.download_as_bytes()
        if hashlib.md5(data).hexdigest() != md5_hex(blob.md5_hash):
            raise ValueError(f"download md5 mismatch: {entry.source_uri}")
        raw_md5 = hashlib.md5(data).hexdigest()
        if entry.path.endswith("/results.json") and len(data) > TRIM_MIN_BYTES:
            data = trim_results(data)
        target = tree / entry.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return entry.path, hashlib.sha256(data).hexdigest(), len(data), raw_md5, str(blob.generation)

    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        rows = list(pool.map(fetch, entries))
    (workdir / RECOLLECTED_TSV).write_text(
        "path\tsha256\tbytes\tsource_md5\tgeneration\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows)
    )
    cells = rebuild_cells(tree, workdir / "cells_out")
    (workdir / CELLS_JSON).write_text(json.dumps(cells, indent=1, sort_keys=True) + "\n")
    bucket_name, prefix = split_uri(dest.rstrip("/"))
    bucket = client.bucket(bucket_name)
    bucket.blob(f"{prefix}/{RECOLLECTED_TSV}").upload_from_filename(workdir / RECOLLECTED_TSV)
    bucket.blob(f"{prefix}/{CELLS_JSON}").upload_from_filename(workdir / CELLS_JSON)
    trimmed = [e for e in entries if is_trimmed(e)]
    for entry in trimmed:
        bucket.blob(f"{prefix}/{TRIMMED_DIR}/{entry.path}").upload_from_filename(tree / entry.path)
    print(f"re-collected {len(rows)} objects ({len(trimmed)} trimmed); {len(cells)} cells -> {dest}")


def load_tables(cache_root: Path):
    """``tables.py`` with its frozen GCS prefixes pointed at ``cache_root`` (a tree laid out like ``cache/``)."""
    spec = importlib.util.spec_from_file_location(TABLES_MODULE, TABLES)
    tables = importlib.util.module_from_spec(spec)
    sys.modules[TABLES_MODULE] = tables
    spec.loader.exec_module(tables)
    tab9 = cache_root / "tab9"
    tables.FROZEN_PREFIXES = {
        "marin-us-central1/metadata/": tab9 / "may_summaries",
        "marin-us-central1/evaluation/lm_evaluation_harness/": tab9 / "ray_era",
        "marin-us-east5/": tab9 / "may_results" / "marin-us-east5",
    }
    sys.modules.pop(tables.BUILDER_MODULE, None)
    return tables


def rebuild_cells(cache_root: Path, out_dir: Path) -> dict[str, float]:
    """Every printed value of ``tab:domain_specific`` computed from the files under ``cache_root``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = load_tables(cache_root)
    try:
        return tables.domain_specific(out_dir)
    finally:
        sys.modules.pop(tables.BUILDER_MODULE, None)
        sys.modules.pop(TABLES_MODULE, None)


def tab11_recollect(job_dir: Path, out: Path) -> FamilyResult:
    """Compare the job's re-collected files and cells with the frozen cache."""
    entries = {e.path: e for e in gcs_entries()}
    with open(job_dir / RECOLLECTED_TSV) as fh:
        rows = {r["path"]: r for r in csv.DictReader(fh, delimiter="\t")}
    result = FamilyResult(
        family="tab11_recollect",
        labels=LABELS,
        inputs={
            "job_dir": str(job_dir),
            RECOLLECTED_TSV: sha256_file(job_dir / RECOLLECTED_TSV),
            CELLS_JSON: sha256_file(job_dir / CELLS_JSON),
        },
        notes="sha256 of every re-collected (and, for the 33 medical results.json, re-trimmed) file vs the MANIFEST; "
        "the trimmed files also re-hashed locally after download; every printed value rebuilt from the "
        "re-collected tree vs the frozen cache",
    )
    result.checks.append(exact("files re-collected", sorted(rows), sorted(entries)))
    for path, entry in sorted(entries.items()):
        result.checks.append(exact(f"sha256 {path}", rows[path]["sha256"], entry.sha256))
        if is_trimmed(entry):
            local = job_dir / TRIMMED_DIR / path
            result.checks.append(exact(f"downloaded trimmed sha256 {path}", sha256_file(local), entry.sha256))
    recomputed = json.loads((job_dir / CELLS_JSON).read_text())
    with tempfile.TemporaryDirectory() as tmp:
        frozen = rebuild_cells(CACHE, Path(tmp))
    result.checks.append(exact("cell keys", sorted(recomputed), sorted(frozen)))
    for key in sorted(frozen):
        result.checks.append(exact(f"cell {key}", recomputed.get(key), frozen[key]))
    write_result(result, out)
    return result


def summary(result: FamilyResult) -> str:
    return f"{result.family}: {result.match.value} {result.counts()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    meta = sub.add_parser("tab11-metadata")
    meta.add_argument("--out", type=Path, default=DEFAULT_OUT)
    job = sub.add_parser("tab11-job")
    job.add_argument("--dest", required=True)
    job.add_argument("--workdir", type=Path, default=Path("tab11_work"))
    comp = sub.add_parser("tab11-recollect")
    comp.add_argument("--job-dir", type=Path, required=True)
    comp.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.command == "tab11-job":
        tab11_job(args.dest, args.workdir)
        return
    result = tab11_metadata(args.out) if args.command == "tab11-metadata" else tab11_recollect(args.job_dir, args.out)
    print(summary(result))
    for check in result.checks:
        if check.match.value == "diff":
            print(f"  DIFF {check.name}: computed {check.computed} cached {check.cached}")
    sys.exit(1 if result.match.value == "diff" else 0)


if __name__ == "__main__":
    main()
