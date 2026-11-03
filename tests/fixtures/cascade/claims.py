# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claim fixture: the cascade's F1 and relative throughput against the LLM curator, from the planner series."""

import json
from pathlib import Path

SERIES = Path(__file__).parent / "planner_series.json"
# The planner's fleet: 1,000 TPU chips and 5,000 CPU cores, five cores counted as one chip.
FLEET_CHIPS, FLEET_CORES, CORES_PER_CHIP = 1000, 5000, 5
SECONDS_PER_DAY = 86400


def c25() -> dict[str, float]:
    anchors = json.loads(SERIES.read_text())["anchors"]
    return {"f1": anchors["v2"]["f1"], "speedup": _chip_seconds(anchors["lpv11"]) / _chip_seconds(anchors["v2"])}


def _chip_seconds(pipeline: dict) -> float:
    """Accelerator-seconds for the whole corpus, end to end (extraction included)."""
    per_day = {"tpu": FLEET_CHIPS, "cpu": FLEET_CORES / CORES_PER_CHIP}
    return sum(stage["days"] * per_day[stage["device"]] * SECONDS_PER_DAY for stage in pipeline["breakdown"])
