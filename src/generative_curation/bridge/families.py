# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Schema and loader for recompute families (``sections/<section>/configs/<family>.yaml``) and the site file.

A family file names the as-run entry point, the paper artifacts it recomputes (LaTeX labels) at one tier, the
job's resources, and its cells. ``command`` is a list of tokens formatted per cell with the cell's fields plus
``region``, ``bucket`` (the region's bucket), ``output`` (``{output_root}/{family}`` in that bucket),
``wandb_entity`` and ``wandb_project``. A token ``@injob/<file>`` stands for a helper script of this package
that runs inside the pinned Marin checkout (it is passed inline, ``python -c "$(cat ...)"``).

``marin`` names the as-run Marin tree the family's code is at: a pin of the site file (``paper-asrun`` for the
paper's original runs, ``rerun-asrun-20261201`` for the corpora, reproductions and runs added afterwards). Every
``iris`` family names one; its jobs are submitted from that pin's checkout.

``runner`` says whether the family is an Iris job (``iris``), runs elsewhere (``external``: APIs, university-cluster
GPUs, a laptop) or cannot run from the pinned tree (``archival``: its code is Ray-era or lost). Only ``iris``
families have cells. ``blocker`` records what still stops an ``iris`` family from running as specified.
Loading is strict: an unknown key, a missing field or a cell without ``cell``/``region`` is an error.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from generative_curation.registry import SECTIONS, SECTIONS_DIR, TIERS

CONFIGS_DIR = "configs"
DEFAULT_SITE = Path(__file__).with_name("site.yaml")
INJOB_PREFIX = "@injob/"
INJOB_DIR = Path(__file__).with_name("injob")
_FAMILY_RE = re.compile(r"^[a-z][a-z0-9-]*$")  # also the form of a Marin pin name
_SECRET_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


class FamilyError(ValueError):
    """A family or site file does not match the schema."""


class Runner(StrEnum):
    IRIS = "iris"
    EXTERNAL = "external"
    ARCHIVAL = "archival"


@dataclass(frozen=True)
class MarinPin:
    """One as-run Marin tree: the hidden ref it is pinned to and its submodule checkout."""

    ref: str  # e.g. refs/marin/heads/gencur/paper-asrun
    workdir: str  # the submodule checkout, relative to the repo root


@dataclass(frozen=True)
class Site:
    iris: str  # the submitting CLI, e.g. "iris --cluster=marin"
    marin: Mapping[str, MarinPin]  # pin name -> tree; a family's `marin` field picks one
    priority: str
    output_root: str  # formatted with {bucket}
    wandb_entity: str
    wandb_project: str
    buckets: Mapping[str, str]
    excludes: tuple[str, ...]

    def bucket(self, region: str) -> str:
        if region not in self.buckets:
            raise FamilyError(f"region {region!r} has no bucket in the site file")
        return self.buckets[region]

    def pin(self, name: str) -> MarinPin:
        if name not in self.marin:
            raise FamilyError(f"Marin pin {name!r} is not in the site file (known: {sorted(self.marin)})")
        return self.marin[name]


@dataclass(frozen=True)
class Resources:
    cpu: float
    memory: str
    disk: str
    tpu: str | None
    extras: tuple[str, ...]
    timeout: int
    max_retries: int
    preemptible: bool | None  # None: the cluster's heuristic


@dataclass(frozen=True)
class Family:
    name: str
    section: str
    tier: int
    runner: Runner
    artifacts: tuple[str, ...]
    summary: str
    entry: str  # the as-run entry point (a path in the pinned checkout) or, off Iris, what runs
    compare: str  # what a run's output is checked against
    blocker: str | None
    marin: str | None  # the site's Marin pin the entry point is at; required for an Iris family
    command: tuple[str, ...]
    resources: Resources | None
    env: Mapping[str, str]
    secrets: tuple[str, ...]
    cells: tuple[Mapping[str, Any], ...]
    path: Path


_SITE_KEYS = {"iris", "marin", "priority", "output_root", "wandb", "buckets", "excludes"}
_PIN_KEYS = {"ref", "workdir"}
_FAMILY_KEYS = {
    "family", "tier", "runner", "artifacts", "summary", "entry", "compare", "blocker", "marin",
    "command", "resources", "env", "secrets", "cells",
}  # fmt: skip
_IRIS_ONLY = {"command", "resources", "env", "secrets", "cells"}
_RESOURCE_KEYS = {"cpu", "memory", "disk", "tpu", "extras", "timeout", "max_retries", "preemptible"}


def load_site(path: Path = DEFAULT_SITE) -> Site:
    data = _mapping(yaml.safe_load(path.read_text()), path)
    _keys(data, _SITE_KEYS, _SITE_KEYS, path)
    wandb = _mapping(data["wandb"], path)
    _keys(wandb, {"entity", "project"}, {"entity", "project"}, path)
    pins = {}
    for name, raw in _mapping(data["marin"], path).items():
        if not _FAMILY_RE.match(str(name)):
            raise FamilyError(f"{path}: Marin pin {name!r} must be lowercase-hyphenated")
        pin = _mapping(raw, path)
        _keys(pin, _PIN_KEYS, _PIN_KEYS, path)
        pins[str(name)] = MarinPin(ref=str(pin["ref"]), workdir=str(pin["workdir"]))
    return Site(
        iris=str(data["iris"]),
        marin=pins,
        priority=str(data["priority"]),
        output_root=str(data["output_root"]),
        wandb_entity=str(wandb["entity"]),
        wandb_project=str(wandb["project"]),
        buckets={str(k): str(v) for k, v in _mapping(data["buckets"], path).items()},
        excludes=tuple(str(e) for e in data["excludes"]),
    )


def load_families(root: Path) -> tuple[Family, ...]:
    """Every family under ``sections/*/configs/``, in section order then file name."""
    families = []
    for section in SECTIONS:
        for path in sorted((root / SECTIONS_DIR / section / CONFIGS_DIR).glob("*.yaml")):
            families.append(load_family(path, section))
    names = [f.name for f in families]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise FamilyError(f"family names must be unique across sections: {duplicates}")
    return tuple(families)


def load_family(path: Path, section: str) -> Family:
    data = _mapping(yaml.safe_load(path.read_text()), path)
    if data.get("runner") not in {r.value for r in Runner}:
        raise FamilyError(f"{path}: runner must be one of {[r.value for r in Runner]}")
    runner = Runner(data["runner"])
    required = {"family", "tier", "runner", "artifacts", "summary", "entry", "compare"}
    if runner == Runner.IRIS:
        required |= {"marin", "command", "resources", "cells"}
    _keys(data, required, _FAMILY_KEYS if runner == Runner.IRIS else _FAMILY_KEYS - _IRIS_ONLY, path)
    name = str(data["family"])
    if not _FAMILY_RE.match(name) or path.stem != name:
        raise FamilyError(f"{path}: family {name!r} must be lowercase-hyphenated and match the file name")
    if data["tier"] not in TIERS:
        raise FamilyError(f"{path}: tier must be one of {TIERS}")
    marin = None if data.get("marin") is None else str(data["marin"])
    if marin is not None and not _FAMILY_RE.match(marin):
        raise FamilyError(f"{path}: marin {marin!r} must name a pin of the site file")
    secrets = tuple(str(s) for s in data.get("secrets", ()))
    for secret in secrets:
        if not _SECRET_RE.match(secret):
            raise FamilyError(f"{path}: secret {secret!r} must be an environment variable name")
    return Family(
        name=name,
        section=section,
        tier=int(data["tier"]),
        runner=runner,
        artifacts=tuple(str(a) for a in data["artifacts"]),
        summary=str(data["summary"]).strip(),
        entry=str(data["entry"]),
        compare=str(data["compare"]).strip(),
        blocker=None if data.get("blocker") is None else str(data["blocker"]).strip(),
        marin=marin,
        command=tuple(str(t) for t in data.get("command", ())),
        resources=_resources(data["resources"], path) if runner == Runner.IRIS else None,
        env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
        secrets=secrets,
        cells=tuple(_cell(c, path) for c in data.get("cells", ())),
        path=path,
    )


def _resources(raw: Any, path: Path) -> Resources:
    data = _mapping(raw, path)
    _keys(data, {"cpu", "memory", "disk", "timeout"}, _RESOURCE_KEYS, path)
    return Resources(
        cpu=float(data["cpu"]),
        memory=str(data["memory"]),
        disk=str(data["disk"]),
        tpu=None if data.get("tpu") is None else str(data["tpu"]),
        extras=tuple(str(e) for e in data.get("extras", ())),
        timeout=int(data["timeout"]),
        max_retries=int(data.get("max_retries", 0)),
        preemptible=data.get("preemptible"),
    )


def _cell(raw: Any, path: Path) -> Mapping[str, Any]:
    cell = _mapping(raw, path)
    if "cell" not in cell or "region" not in cell:
        raise FamilyError(f"{path}: every cell needs `cell` and `region`: {cell}")
    return cell


def _mapping(value: Any, path: Path) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FamilyError(f"{path}: expected a mapping, got {type(value).__name__}")
    return value


def _keys(data: Mapping[str, Any], required: set[str], allowed: set[str], path: Path) -> None:
    missing, unknown = required - data.keys(), data.keys() - allowed
    if missing or unknown:
        raise FamilyError(f"{path}: missing {sorted(missing)}, unknown {sorted(unknown)}")
