# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Tier 0 cache: ``MANIFEST.tsv`` files that pin every cached file by size and sha256.

One row per file, tab-separated, under the header ``MANIFEST_COLUMNS``: ``path`` (relative to the manifest's
directory), ``bytes``, ``sha256``, then its provenance: ``source_uri`` with ``gcs_generation`` and
``gcs_time_created`` for a GCS object, ``wandb_run_id`` and ``wandb_created_at`` for a W&B run,
``local_mtime`` and ``git_state`` for a local file, the snapshot cutoff ``asof``, the producing ``tool`` at
``tool_commit``, and ``used_by``, the labels and claim ids that read the file. Provenance fields that do not
apply are empty. An input is covered by the nearest manifest at or above it.
"""

import csv
import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import astuple, dataclass
from pathlib import Path

MANIFEST_NAME = "MANIFEST.tsv"
MANIFEST_COLUMNS = (
    "path",
    "bytes",
    "sha256",
    "source_uri",
    "gcs_generation",
    "gcs_time_created",
    "wandb_run_id",
    "wandb_created_at",
    "local_mtime",
    "git_state",
    "asof",
    "tool",
    "tool_commit",
    "used_by",
)
_CHUNK = 1 << 20


@dataclass(frozen=True)
class CacheEntry:
    path: str
    bytes: int
    sha256: str
    source_uri: str
    gcs_generation: str
    gcs_time_created: str
    wandb_run_id: str
    wandb_created_at: str
    local_mtime: str
    git_state: str
    asof: str
    tool: str
    tool_commit: str
    used_by: str


@dataclass(frozen=True)
class CacheProblem:
    path: str
    message: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def describe_file(base: Path, path: Path, **provenance: str) -> CacheEntry:
    """A manifest row for ``path`` (relative to the manifest directory ``base``); unnamed provenance is empty."""
    unknown = set(provenance) - set(MANIFEST_COLUMNS[3:])
    if unknown:
        raise ValueError(f"unknown provenance fields {sorted(unknown)}")
    fields = {name: provenance.get(name, "") for name in MANIFEST_COLUMNS[3:]}
    return CacheEntry(
        path=path.relative_to(base).as_posix(), bytes=path.stat().st_size, sha256=sha256_file(path), **fields
    )


def read_manifest(manifest: Path) -> list[CacheEntry]:
    with manifest.open(newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows or tuple(rows[0]) != MANIFEST_COLUMNS:
        raise ValueError(f"{manifest}: the header must be {'\t'.join(MANIFEST_COLUMNS)!r}")
    entries = []
    for line, row in enumerate(rows[1:], start=2):
        if len(row) != len(MANIFEST_COLUMNS):
            raise ValueError(f"{manifest}:{line}: expected {len(MANIFEST_COLUMNS)} fields, got {len(row)}")
        path, size, *rest = row
        entries.append(CacheEntry(path, int(size), *rest))
    return entries


def write_manifest(manifest: Path, entries: Iterable[CacheEntry]) -> None:
    rows = sorted(entries, key=lambda e: e.path)
    for entry in rows:
        if any(ch in str(field) for field in astuple(entry) for ch in "\t\n\r"):
            raise ValueError(f"{entry.path}: manifest fields cannot hold tabs or newlines")
    with manifest.open("w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE)
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(astuple(entry) for entry in rows)


def nearest_manifest(path: Path, root: Path) -> Path | None:
    """The manifest in the closest directory at or above ``path``, searching no higher than ``root``."""
    directory = path if path.is_dir() else path.parent
    while True:
        candidate = directory / MANIFEST_NAME
        if candidate.is_file():
            return candidate
        if directory == root or directory == directory.parent:
            return None
        directory = directory.parent


def verify_inputs(root: Path, inputs: Sequence[str]) -> list[CacheProblem]:
    """Check each input (a file, or every file under a directory) against its manifest row."""
    problems: list[CacheProblem] = []
    manifests: dict[Path, dict[str, CacheEntry]] = {}
    for item in inputs:
        target = root / item
        if not target.exists():
            problems.append(CacheProblem(item, "missing"))
            continue
        manifest = nearest_manifest(target, root)
        if manifest is None:
            problems.append(CacheProblem(item, f"not covered by any {MANIFEST_NAME}"))
            continue
        if manifest not in manifests:
            manifests[manifest] = {e.path: e for e in read_manifest(manifest)}
        problems.extend(_check_target(target, manifest.parent, manifests[manifest], item))
    return problems


def _check_target(target: Path, base: Path, entries: dict[str, CacheEntry], item: str) -> list[CacheProblem]:
    if target.is_file():
        files = [target]
    else:
        files = sorted(p for p in target.rglob("*") if p.is_file() and p.name != MANIFEST_NAME)
    problems = []
    for path in files:
        relative = path.relative_to(base).as_posix()
        entry = entries.get(relative)
        if entry is None:
            problems.append(CacheProblem(relative, "not listed in its manifest"))
        elif path.stat().st_size != entry.bytes or sha256_file(path) != entry.sha256:
            problems.append(CacheProblem(relative, "size or sha256 differs from its manifest row"))
    if target.is_dir():
        prefix = target.relative_to(base).as_posix().rstrip("/") + "/"
        for relative in sorted(entries):
            if (relative.startswith(prefix) or prefix == "./") and not (base / relative).is_file():
                problems.append(CacheProblem(relative, "listed in the manifest but missing"))
    return problems
