# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""W&B side of the snapshot: run metadata and summary scalars (no histories, no artifacts) and the as-of rule.

The Uncheatable cache follows ``plot_olmixexact_uncheatable_by_size._pull_wandb`` at the paper's code as it would
have run at a refresh time ``T``: among runs whose record existed (``created_at <= T``) and whose summary was last
written before ``T`` (``_timestamp <= T``), keep one per canonical stem, preferring the unsuffixed run, then the
highest ``_step``; tokens come from the stem's GCS run summary. It follows the bundle's Fig 7 reconstruction.
"""

import os
import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path

import wandb

from tools.snapshot.gcs_asof import parse_time

NAME_RE = re.compile(
    r"(?P<stem>curation-(?P<method>.+)-expFM_natural-(?P<budget>[0-9eE+.\-]+)-d(?P<dim>\d+)-L\d+-B\d+)"
    r"(?P<suffix>-[a-z0-9]+)?$"
)
MACRO_BPB = "eval/uncheatable_eval/macro_bpb"
META_KEYS = (MACRO_BPB, "eval/uncheatable_eval/macro_loss", "_step", "_timestamp", "_runtime")
TIMEOUT = 120


def api(env_file: Path | None) -> wandb.Api:
    """A W&B client; with ``env_file``, keyed from its ``WANDB_API_KEY`` line (never printed), else W&B's own login."""
    for line in env_file.read_text().splitlines() if env_file else ():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key.strip() == "WANDB_API_KEY":
            os.environ["WANDB_API_KEY"] = value.strip().strip("'\"")
    return wandb.Api(timeout=TIMEOUT)


def run_meta(client: wandb.Api, project: str, name_regex: str) -> list[dict]:
    """The bundle's W&B metadata record per run: identity, times and the summary scalars in ``META_KEYS``."""
    out = []
    for r in client.runs(project, filters={"display_name": {"$regex": name_regex}}, per_page=500):
        summary = r.summary._json_dict
        out.append(
            {
                "name": r.name,
                "id": r.id,
                "state": r.state,
                "created_at": r.created_at,
                "heartbeat_at": getattr(r, "heartbeat_at", None) or r._attrs.get("heartbeatAt"),
                "updated_at": r._attrs.get("updatedAt"),
                **{k: summary.get(k) for k in META_KEYS},
            }
        )
    return out


def uncheatable_asof(
    meta: Iterable[dict], summaries: Mapping[str, dict], summary_created: Mapping[str, str], refresh: datetime
) -> list[dict]:
    """The Uncheatable cache as pulled at ``refresh`` (order: first appearance of each stem in ``meta``).

    ``summaries`` maps a stem to its run-summary JSON (tokens); ``summary_created`` to that object's creation
    time as the wave-2 listing printed it (seconds, no zone).
    """
    t = refresh.timestamp()
    best: dict[str, tuple[tuple[int, int], dict]] = {}
    for r in meta:
        m = NAME_RE.match(r["name"])
        if not m or parse_time(r["created_at"]) > refresh:
            continue
        value = r.get(MACRO_BPB)
        if not isinstance(value, int | float) or (r.get("_timestamp") or 0) > t:
            continue
        stem = m.group("stem")
        rank = (0 if m.group("suffix") else 1, int(r.get("_step") or 0))
        if stem not in best or rank > best[stem][0]:
            best[stem] = (
                rank,
                {
                    "stem": stem,
                    "method": m.group("method"),
                    "dim": int(m.group("dim")),
                    "macro_bpb": float(value),
                    "wandb_run": r["name"],
                    "wandb_created_at": r["created_at"],
                },
            )
    rows = []
    for stem, (_, rec) in best.items():
        if stem not in summaries:
            continue
        tokens = (summaries[stem].get("tokens") or {}).get("tokens_trained")
        if tokens:
            rows.append({**rec, "tokens": float(tokens), "summary_created": summary_created.get(stem)})
    return rows


def pull_wandb_asof(meta: Iterable[dict], methods: set[str], refresh: datetime) -> list[dict]:
    """The as-run ``_pull_wandb`` (stem, method, dim, macro_bpb per stem, same preference) as of ``refresh``."""
    t = refresh.timestamp()
    best: dict[str, tuple[tuple[int, int], dict]] = {}
    for r in meta:
        m = NAME_RE.match(r["name"])
        if not m or m.group("method") not in methods or parse_time(r["created_at"]) > refresh:
            continue
        value = r.get(MACRO_BPB)
        if not isinstance(value, int | float) or isinstance(value, bool) or (r.get("_timestamp") or 0) > t:
            continue
        stem = m.group("stem")
        rank = (0 if m.group("suffix") else 1, int(r.get("_step") or 0))
        if stem not in best or rank > best[stem][0]:
            best[stem] = (
                rank,
                {"stem": stem, "method": m.group("method"), "dim": int(m.group("dim")), "macro_bpb": float(value)},
            )
    return [rec for _, rec in best.values()]


def join_tokens(rows: Iterable[dict], summaries: Mapping[str, dict]) -> list[dict]:
    """The as-run ``_join_tokens``: keep rows whose run summary exists and records ``tokens_trained``."""
    kept = []
    for row in rows:
        tokens = (summaries.get(row["stem"], {}).get("tokens") or {}).get("tokens_trained")
        if tokens:
            kept.append({**row, "tokens": float(tokens)})
    return kept


def run_record(r: wandb.apis.public.Run, config_keys: re.Pattern, summary_keys: re.Pattern) -> dict:
    """The bundle's record of a run: identity, state, tags, the config and summary keys the claims use."""
    config = {k: v for k, v in _flatten(r.config) if config_keys.search(k.split(".")[-1]) or config_keys.search(k)}
    summary = {
        k: r.summary.get(k)
        for k in r.summary.keys()
        if summary_keys.match(k) and not isinstance(r.summary.get(k), dict)
    }
    return {
        "path": "/".join(r.path),
        "name": r.name,
        "state": r.state,
        "created_at": r.created_at,
        "heartbeat_at": getattr(r, "heartbeat_at", None),
        "tags": list(r.tags),
        "config": config,
        "summary": summary,
    }


def _flatten(d: Mapping | None, prefix: str = ""):
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            yield from _flatten(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v
