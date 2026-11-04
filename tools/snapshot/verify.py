# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare rebuilt files with the frozen bundle, by the sha256 in each section's MANIFEST.

Every bundle file a family answers for must be rebuilt byte for byte, and the family must not produce files the
bundle lacks. A JSON file that differs gets a short description of where (keys or list positions).
"""

import hashlib
import json
from pathlib import Path

from generative_curation.cache import CacheEntry, read_manifest
from generative_curation.recompute.parity import Check, FamilyResult, Match
from tools.snapshot.families import REPO, Rebuild

MAX_PLACES = 6


def bundle_index(repo: Path = REPO) -> dict[str, CacheEntry]:
    """Every frozen cache file, keyed by its path from the repository root."""
    index = {}
    for manifest in sorted(repo.glob("sections/*/cache/MANIFEST.tsv")):
        base = manifest.parent.relative_to(repo).as_posix()
        index.update({f"{base}/{e.path}": e for e in read_manifest(manifest)})
    return index


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_places(a: object, b: object, where: str = "") -> list[str]:
    """Where two JSON values differ: dotted keys and ``[i]`` list positions, outermost first."""
    if type(a) is not type(b):
        return [where or "<root>"]
    if isinstance(a, dict):
        out = [f"{where}.{k}" if where else str(k) for k in sorted(set(a) ^ set(b), key=str)]
        for k in sorted(set(a) & set(b), key=str):
            out += json_places(a[k], b[k], f"{where}.{k}" if where else str(k))
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{where}[len {len(a)} vs {len(b)}]"]
        return [p for i, (x, y) in enumerate(zip(a, b, strict=True)) for p in json_places(x, y, f"{where}[{i}]")]
    return [] if a == b else [where or "<root>"]


def describe_difference(rebuilt: bytes, frozen: Path) -> str:
    old = frozen.read_bytes()
    try:
        places = json_places(json.loads(rebuilt), json.loads(old))
    except ValueError:
        return f"{len(rebuilt):,} B rebuilt vs {len(old):,} B frozen"
    if not places:
        return "same JSON value, different bytes (serialization)"
    more = f" (+{len(places) - MAX_PLACES} more)" if len(places) > MAX_PLACES else ""
    return "differs at " + ", ".join(places[:MAX_PLACES]) + more


def compare(rebuild: Rebuild, index: dict[str, CacheEntry], repo: Path = REPO) -> FamilyResult:
    checks = list(rebuild.checks)
    produced = {f.path: f.data for f in rebuild.files}
    covered = sorted(p for p in index if rebuild.covers(p))
    for path in covered:
        entry = index[path]
        if path not in produced:
            checks.append(Check(path, "not rebuilt", entry.sha256, Match.DIFF))
            continue
        data = produced.pop(path)
        digest = sha256(data)
        reason = "" if digest == entry.sha256 else describe_difference(data, repo / path)
        checks.append(
            Check(path, digest, entry.sha256, Match.EXACT if digest == entry.sha256 else Match.DIFF, None, reason)
        )
    checks += [Check(path, sha256(data), "not in the bundle", Match.DIFF) for path, data in sorted(produced.items())]
    labels = sorted({label.strip() for p in covered for label in index[p].used_by.split(";") if label.strip()})
    return FamilyResult(rebuild.family, labels, {}, checks, notes="; ".join(rebuild.notes))


def write_files(rebuild: Rebuild, out_dir: Path) -> None:
    for f in rebuild.files:
        target = out_dir / f.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f.data)


def verify_dir(out_dir: Path, index: dict[str, CacheEntry]) -> FamilyResult:
    """Re-check every file under ``out_dir`` (written by ``rebuild``) against the bundle."""
    checks = []
    for target in sorted(p for p in (out_dir / "sections").rglob("*") if p.is_file()):
        path = target.relative_to(out_dir).as_posix()
        data = target.read_bytes()
        entry = index.get(path)
        if entry is None:
            checks.append(Check(path, sha256(data), "not in the bundle", Match.DIFF))
            continue
        same = sha256(data) == entry.sha256
        reason = "" if same else describe_difference(data, REPO / path)
        checks.append(Check(path, sha256(data), entry.sha256, Match.EXACT if same else Match.DIFF, None, reason))
    return FamilyResult("snapshot_verify", [], {"out_dir": str(out_dir)}, checks)
