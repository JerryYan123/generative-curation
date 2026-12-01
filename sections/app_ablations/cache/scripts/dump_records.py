"""Freeze every olmixexact olmix51 bpb record for the filter/extraction ablation arms to JSON."""
import dataclasses
import json
import logging
import sys
from pathlib import Path

from experiments.scaling_law_sweeps.plot_core_v2_by_size_10k import OLMIXEXACT_COMPARE_METHODS
from experiments.scaling_law_sweeps.plot_olmo_bpb_by_size_10k import _load_records

logging.basicConfig(level=logging.INFO)
out = Path(sys.argv[1])
recs = _load_records(OLMIXEXACT_COMPARE_METHODS)
rows = [dataclasses.asdict(r) for r in recs]
out.write_text(json.dumps(rows, indent=1, sort_keys=True))
print(f"wrote {len(rows)} records to {out}")
