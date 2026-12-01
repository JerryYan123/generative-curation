# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn a family's cells into Iris job specs and print them as ``iris job run`` commands.

Each cell becomes one job named ``gencur-<family>-<cell>``. The command runs from the checkout of the family's
Marin pin (``site.marin[family.marin].workdir``), so the printed line is
``(cd third_party/marin && iris ... job run ... -- <command>)``. Secrets are forwarded by name
(``-e HF_TOKEN "${HF_TOKEN}"``); no value is ever written.
"""

import dataclasses
import os
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from generative_curation.bridge.families import INJOB_DIR, INJOB_PREFIX, Family, FamilyError, Resources, Runner, Site

JOB_PREFIX = "gencur"
MAX_JOB_NAME = 200  # the as-run launchers truncate Iris job names here
LARGE_REQUEST_GB = 4  # Iris needs --enable-extra-resources at or above 4 GB of memory or 10 GB of disk
LARGE_DISK_GB = 10
_NAME_RE = re.compile(r"[^a-z0-9_.-]+")
_SPLAT_RE = re.compile(r"^\*\{(\w+)\}$")  # "*{args}": the cell's field, split into separate arguments
CELL_RESOURCES = ("tpu", "cpu", "memory", "disk")  # cell fields that override the family's resources
_SIZE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([KMGT]?)B?$", re.IGNORECASE)
_GB = {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3, "": 1e-9}


@dataclass(frozen=True)
class JobSpec:
    """One Iris job: everything ``iris job run`` needs, with the command already formatted."""

    name: str
    family: str
    tier: int
    marin: str  # the site's Marin pin the job is submitted from
    region: str
    command: tuple[str, ...]
    resources: Resources
    env: tuple[tuple[str, str], ...]
    secrets: tuple[str, ...]


def job_specs(family: Family, site: Site, artifact: str | None = None) -> tuple[JobSpec, ...]:
    """The family's jobs, one per cell; empty for a family that does not run on Iris.

    With ``artifact``, a cell that lists its ``artifacts`` is kept only if it serves that artifact.
    """
    if family.runner != Runner.IRIS:
        return ()
    assert family.resources is not None and family.marin is not None
    site.pin(family.marin)
    cells = [c for c in family.cells if artifact is None or artifact in c.get("artifacts", (artifact,))]
    specs = [_job_spec(family, site, cell) for cell in cells]
    names = [s.name for s in specs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise FamilyError(f"{family.path}: cells map to the same job name: {duplicates}")
    return tuple(specs)


def _job_spec(family: Family, site: Site, cell: Mapping[str, Any]) -> JobSpec:
    region = str(cell["region"])
    bucket = site.bucket(region)
    base = {
        "region": region,
        "bucket": bucket,
        "output_root": site.output_root.format(bucket=bucket),
        "output": f"{site.output_root.format(bucket=bucket)}/{family.name}",
        "wandb_entity": site.wandb_entity,
        "wandb_project": site.wandb_project,
    }
    # Cell strings may use the site fields (e.g. `html_dir: "{output}/html/"`).
    context = {**{k: v.format_map(base) if isinstance(v, str) else v for k, v in cell.items()}, **base}
    name = job_name(family.name, str(cell["cell"]))
    try:
        command = tuple(word for t in family.command for word in _tokens(t, context))
        env = tuple((k, v.format_map(context)) for k, v in family.env.items())
    except KeyError as missing:
        raise FamilyError(f"{family.path}: cell {cell['cell']!r} has no field {missing}") from missing
    assert family.resources is not None and family.marin is not None
    overrides = {k: _resource(k, cell[k]) for k in CELL_RESOURCES if k in cell}
    resources = dataclasses.replace(family.resources, **overrides)
    return JobSpec(name, family.name, family.tier, family.marin, region, command, resources, env, family.secrets)


def _resource(key: str, value: Any) -> Any:
    if value is None:
        return None
    return float(value) if key == "cpu" else str(value)


def job_name(family: str, cell: str) -> str:
    name = _NAME_RE.sub("-", f"{JOB_PREFIX}-{family}-{cell}".lower()).strip("-.")
    if len(name) > MAX_JOB_NAME:
        raise FamilyError(f"job name longer than {MAX_JOB_NAME} characters: {name}")
    return name


def _tokens(token: str, context: Mapping[str, Any]) -> list[str]:
    if token.startswith(INJOB_PREFIX):
        path = INJOB_DIR / token.removeprefix(INJOB_PREFIX)
        if not path.is_file():
            raise FamilyError(f"no in-job helper {path}")
        return [token]
    splat = _SPLAT_RE.match(token)
    if splat:
        value = context[splat.group(1)]
        words = [str(v) for v in value] if isinstance(value, list) else shlex.split(str(value))
        return [w.format_map(context) for w in words]
    return [token.format_map(context)]


def render(spec: JobSpec, site: Site, repo_root: Path) -> str:
    """The shell line that submits ``spec`` from the checkout of its Marin pin."""
    checkout = site.pin(spec.marin).workdir
    workdir = repo_root.resolve() / checkout
    args = [*shlex.split(site.iris), "job", "run", "--no-wait", "--job-name", spec.name, "--region", spec.region]
    r = spec.resources
    if r.tpu:
        args += ["--tpu", r.tpu]
    args += ["--cpu", f"{r.cpu:g}", "--memory", r.memory, "--disk", r.disk]
    if r.tpu or _gb(r.memory) >= LARGE_REQUEST_GB or _gb(r.disk) >= LARGE_DISK_GB:
        args.append("--enable-extra-resources")
    for extra in r.extras:
        args += ["--extra", extra]
    if r.preemptible is not None:
        args.append("--preemptible" if r.preemptible else "--no-preemptible")
    args += ["--priority", site.priority, "--max-retries", str(r.max_retries), "--timeout", str(r.timeout)]
    words = [shlex.join(args)]
    words += [f'-e {name} "${{{name}}}"' for name in spec.secrets]
    words += [shlex.join(["-e", k, v]) for k, v in spec.env]
    words += [shlex.join(["--exclude", e]) for e in site.excludes]
    words.append("--")
    words.append(" ".join(_command_word(t, workdir) for t in spec.command))
    return f"(cd {shlex.quote(str(Path(checkout)))} && {' '.join(words)})"


def _command_word(token: str, workdir: Path) -> str:
    if token.startswith(INJOB_PREFIX):
        helper = INJOB_DIR / token.removeprefix(INJOB_PREFIX)
        return f'"$(cat {shlex.quote(os.path.relpath(helper, workdir))})"'
    return shlex.quote(token)


def _gb(size: str) -> float:
    match = _SIZE_RE.match(size.strip())
    if match is None:
        raise FamilyError(f"cannot parse size {size!r}")
    return float(match.group(1)) * _GB[match.group(2).upper()]


def describe(family: Family, specs: Sequence[JobSpec], site: Site, repo_root: Path) -> str:
    """A family's dry-run block: what it recomputes, its entry point, its blocker, then one line per job."""
    lines = [f"[{family.name}] tier {family.tier}, {family.runner}: {family.summary}"]
    if family.marin:
        pin = site.pin(family.marin)
        lines.append(f"  marin: {family.marin} ({pin.workdir}, {pin.ref})")
    lines.append(f"  entry: {family.entry}")
    lines.append(f"  compare: {family.compare}")
    if family.blocker:
        lines.append(f"  BLOCKER: {family.blocker}")
    if family.runner != Runner.IRIS:
        lines.append("  (not an Iris job)")
        return "\n".join(lines)
    lines.append(f"  {len(specs)} job(s):")
    lines += [f"  {render(spec, site, repo_root)}" for spec in specs]
    return "\n".join(lines)
