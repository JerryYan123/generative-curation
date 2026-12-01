# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one cell of a recompute family on this machine instead of submitting it to Iris.

The bridge (``generative_curation.bridge``) turns each cell into the exact command an Iris job runs from the pinned
as-run Marin checkout. This module runs that same command locally: it syncs the checkout's environment with the
accelerator's extra (what an Iris worker does before a job), points the cell's outputs at ``--output-root``, and
starts the command with ``launch/shim/`` on ``PYTHONPATH``. The shim's ``sitecustomize`` adjusts four as-run
assumptions when they do not hold off Iris, and nothing else:

- the region's bucket can be replaced by a data root (a local directory or another bucket) holding the same
  ``tokenized/...`` layout, for hosts outside the paper's GCP regions;
- the GCS region guards are skipped when a data root is given or the host is not a TPU;
- on a GPU or CPU host, the training child's TPU resource request becomes a GPU or CPU one, so Levanter gets the
  matching environment;
- the JAX compilation cache goes under the output root instead of the cluster's temp bucket.

Three opt-in data options exist for hosts without the paper's tokenized caches (e.g. a smoke run on public text):
``train_cache`` replaces a natural cell's training component, ``validation=False`` drops the Paloma, Uncheatable Eval
and LIMA validation sets, and ``tokenizer`` swaps in a tokenizer with the same vocabulary. A run that uses any of them
trains the paper's model, optimizer and budget on other data, so it does not reproduce a paper number.

The as-run code is never edited; the same cell on a TPU VM in the paper's region runs unpatched apart from the
output paths that every bridge family already redirects.
"""

import dataclasses
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from generative_curation.bridge.families import INJOB_DIR, INJOB_PREFIX, Family, FamilyError, Site
from generative_curation.bridge.jobs import JobSpec, job_name, job_specs

SHIM_DIR = Path(__file__).with_name("shim")
WANDB_MODE_FLAG = "--wandb-mode"
ENV_PREFIX = "GENCUR_LAUNCH_"


class Accelerator(StrEnum):
    TPU = "tpu"
    GPU = "gpu"
    CPU = "cpu"


@dataclass(frozen=True)
class LocalRun:
    """Everything needed to run one cell here: where, the environment sync, the command and its environment."""

    spec: JobSpec
    workdir: Path
    setup: tuple[str, ...]
    command: tuple[str, ...]
    env: Mapping[str, str]  # the variables set on top of the caller's environment
    missing_secrets: tuple[str, ...]


def local_run(
    family: Family,
    site: Site,
    repo_root: Path,
    cell: str,
    *,
    accelerator: Accelerator,
    output_root: str,
    data_root: str | None = None,
    wandb_mode: str | None = None,
    gpu_type: str = "auto",
    gpu_count: int | None = None,
    tpu_type: str | None = None,
    train_cache: str | None = None,
    validation: bool = True,
    tokenizer: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> LocalRun:
    """Build the local run of ``family``'s ``cell``, with every output under ``output_root``.

    Args:
        family: a family with Iris cells (its command is what runs).
        site: the bridge site; only its Marin pins, buckets and W&B names are used.
        repo_root: this repository's root (the Marin checkouts are submodules under it).
        cell: the cell name, as in the family's ``cells``.
        accelerator: the host's accelerator; picks the environment extra and the shim's resource request.
        output_root: a local directory or bucket URI; the family writes under ``{output_root}/{family}``.
        data_root: replaces the cell region's bucket for inputs (it must hold the same ``tokenized/...`` paths).
        wandb_mode: replaces the command's ``--wandb-mode`` value (e.g. ``offline_no_sync`` without a W&B key).
        gpu_type: the GPU variant name recorded in the resource request on a GPU host.
        gpu_count: GPUs to request on a GPU host; defaults to every visible device.
        tpu_type: the TPU slice of a TPU host (e.g. ``v5p-8``), which the as-run child reads from ``TPU_TYPE``;
            without it the child assumes ``v4-8``.
        train_cache: a Levanter cache that replaces a natural cell's training component (under ``data_root``).
        validation: False drops the validation components (Paloma, Uncheatable Eval, LIMA).
        tokenizer: a tokenizer name to use instead of the method's (same vocabulary, e.g. a public mirror).
        environ: the caller's environment (defaults to ``os.environ``), used only to report missing secrets.
    """
    local_site = dataclasses.replace(site, output_root=output_root.rstrip("/"))
    wanted = job_name(family.name, cell)
    specs = [s for s in job_specs(family, local_site) if s.name == wanted]
    if not specs:
        cells = ", ".join(str(c["cell"]) for c in family.cells) or "none"
        raise FamilyError(f"{family.name} has no cell {cell!r} (cells: {cells})")
    spec = specs[0]
    workdir = repo_root.resolve() / local_site.pin(spec.marin).workdir
    caller = os.environ if environ is None else environ
    venv = Path(caller.get("UV_PROJECT_ENVIRONMENT") or workdir / ".venv")
    command = _command(spec.command, venv, wandb_mode)
    env = dict(spec.env)
    env.setdefault("MARIN_REGION", spec.region)
    if tpu_type:
        env["TPU_TYPE"] = tpu_type
    shim_env = {
        "ACCELERATOR": accelerator.value,
        "REGION": spec.region,
        "OUTPUT_ROOT": local_site.output_root,
        "GPU_TYPE": gpu_type,
    }
    if data_root:
        shim_env["DATA_ROOT"] = data_root.rstrip("/")
    if gpu_count is not None:
        shim_env["GPU_COUNT"] = str(gpu_count)
    if train_cache:
        shim_env["TRAIN_CACHE"] = train_cache.rstrip("/")
    if not validation:
        shim_env["VALIDATION"] = "none"
    if tokenizer:
        shim_env["TOKENIZER"] = tokenizer
    env.update({ENV_PREFIX + k: v for k, v in shim_env.items()})
    env.setdefault("JAX_COMPILATION_CACHE_DIR", f"{local_site.output_root}/{family.name}/jax_cache")
    if wandb_mode in ("offline", "offline_no_sync"):
        env.setdefault("WANDB_DIR", f"{workdir}/wandb")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SHIM_DIR), caller.get("PYTHONPATH", "")) if p)
    needed = [s for s in spec.secrets if not (s == "WANDB_API_KEY" and wandb_mode and wandb_mode != "online")]
    missing = tuple(s for s in needed if not caller.get(s))
    return LocalRun(spec, workdir, setup_command(accelerator), command, env, missing)


def setup_command(accelerator: Accelerator) -> tuple[str, ...]:
    """The environment sync an Iris worker runs before a job, with this host's accelerator extra."""
    return ("uv", "sync", "--frozen", "--all-packages", "--no-dev", "--extra", accelerator.value)


def _command(tokens: Sequence[str], venv: Path, wandb_mode: str | None) -> tuple[str, ...]:
    words = []
    for token in tokens:
        if token.startswith(INJOB_PREFIX):
            words.append((INJOB_DIR / token.removeprefix(INJOB_PREFIX)).read_text())
        else:
            words.append(token)
    if wandb_mode is not None:
        if WANDB_MODE_FLAG not in words:
            raise FamilyError(f"the command has no {WANDB_MODE_FLAG} to replace")
        words[words.index(WANDB_MODE_FLAG) + 1] = wandb_mode
    if words and words[0] == "python":
        words[0] = str(venv / "bin" / "python")  # the environment `uv sync` fills (UV_PROJECT_ENVIRONMENT or .venv)
    return tuple(words)


def describe(run: LocalRun) -> str:
    """The shell lines that reproduce ``run`` by hand, with helper sources abbreviated."""
    shown = [w if "\n" not in w else f"<{len(w.splitlines())}-line in-job helper>" for w in run.command]
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(run.env.items()))
    lines = [
        f"# {run.spec.name}  (family {run.spec.family}, Marin pin {run.spec.marin}, region {run.spec.region})",
        f"cd {shlex.quote(str(run.workdir))}",
        shlex.join(run.setup),
        f"env {env} {shlex.join(shown)}",
    ]
    if run.missing_secrets:
        lines.append(f"# missing secrets in this environment: {', '.join(run.missing_secrets)}")
    return "\n".join(lines)


def execute(run: LocalRun, *, setup: bool, log: Path | None = None, allow_missing_secrets: bool = False) -> int:
    """Run the environment sync (when ``setup``) and then the cell's command; return the command's exit code."""
    if run.missing_secrets and not allow_missing_secrets:
        raise FamilyError(f"set these in the environment first: {', '.join(run.missing_secrets)}")
    if setup:
        subprocess.run(run.setup, cwd=run.workdir, check=True)
    env = {**os.environ, **run.env}
    if log is None:
        return subprocess.run(run.command, cwd=run.workdir, env=env).returncode
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as out:
        proc = subprocess.Popen(run.command, cwd=run.workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.decode(errors="replace")
            out.write(line)
            sys.stdout.write(line)
        return proc.wait()
