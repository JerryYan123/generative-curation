"""Render the filter/extraction ablation figure from the frozen records snapshot.

Runs ``plot_olmixexact_bpb_by_size.main`` with its GCS loader replaced by the snapshot, so the
figure reproduces exactly without rescanning GCS. Usage:
    uv run python scratch/filter_extract_ablation/plot_from_snapshot.py SNAPSHOT.json [plot args...]
"""
import json
import sys

from experiments.scaling_law_sweeps import plot_olmixexact_bpb_by_size as plot
from experiments.scaling_law_sweeps.plot_olmo_bpb_by_size_10k import BpbRecord

snapshot = sys.argv[1]
records = [BpbRecord(**row) for row in json.load(open(snapshot))]
plot._load_records = lambda include: [r for r in records if r.method in include]
plot.main(sys.argv[2:])
