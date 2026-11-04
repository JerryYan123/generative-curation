# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 for ``fig:cascade``, ``tab:arch-sweep`` and ``tab:config-sweep``: the planner series from the planner matrix.

The planner's ``gen_data.js`` (layer 2 row L2-010) drives Marin's ``pipeline_planner/web/engine.js`` at the as-run
tag over the 100k planner matrix (L2-009) and writes ``planner_series.json``. It loads the engine as
``engine_fast.js`` from its own directory: the lost file was ``engine.js`` with its bootstrap at ``B = 2`` (the
bootstrap only sets confidence bounds the series does not store). The script reads the matrix from a Marin checkout
path written into it and the 14 saved configs from ``$HOME/Downloads/``; this wrapper points the one ``ROOT`` line at
a scratch tree holding the matrix and sets ``HOME`` to a scratch folder holding the frozen configs. Nothing else in
either script changes. The output must be byte-identical to the cached series.

    python sections/sec4_gc_cascade/recompute.py planner --gen-data gen_data.js --engine engine.js \
        --matrix pipeline_matrix_100k.json
"""

import argparse
import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from generative_curation.recompute.parity import FamilyResult, Match, exact, same_file, sha256_file, write_result

REPO = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).parent / "cache" / "planner"
SERIES = CACHE / "planner_series.json"
SAVED_CONFIGS = CACHE / "pipeline_configs"
DEFAULT_OUT = REPO / ".cache" / "recompute" / "results"
DEFAULT_WORK = REPO / ".cache" / "recompute" / "planner"
# The script's one machine-specific line: the Marin checkout's pipeline_planner/ folder.
ROOT_LINE = re.compile(r'^const ROOT = "[^"\n]*";$', re.M)
BOOTSTRAP_DEFAULT = "function bootstrapCI(perDocValues, scale, B = 1000) {"
BOOTSTRAP_FAST = "function bootstrapCI(perDocValues, scale, B = 2) {"
# Layer-2 pins: gen_data.js (backup MANIFEST), engine.js at d3ebceb6bc, the matrix's GCS md5 (L2-009).
GEN_DATA_SHA256 = "e2c02059aac67d2d99680ba7884979613c6bdffe677386c772aa5af91f7a5bcf"
ENGINE_SHA256 = "4665031ed1acbf559152bbbc95f561c68ce59b39c02a40147c52a1baca4a4818"
MATRIX_MD5_B64 = "sjTV+Ui1KBc4scPT2JcskQ=="
NODE_HEAP_MB = 2560
LABELS = ["fig:cascade", "tab:arch-sweep", "tab:config-sweep"]


def replace_once(text: str, old: str | re.Pattern, new: str) -> str:
    """``text`` with the single occurrence of ``old`` (a string or a pattern) replaced by ``new``."""
    pattern = old if isinstance(old, re.Pattern) else re.compile(re.escape(old))
    if len(pattern.findall(text)) != 1:
        raise ValueError(f"expected exactly one occurrence of {pattern.pattern!r}")
    return pattern.sub(lambda _: new, text)


def md5_b64(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return base64.b64encode(h.digest()).decode()


def stage(work: Path, gen_data: Path, engine: Path, matrix: Path, saved_configs: Path) -> Path:
    """Lay out the planner's inputs as ``gen_data.js`` expects them; return the folder holding the script."""
    if work.exists():
        shutil.rmtree(work)
    script_dir, root, home = work / "fastpipe_tradeoff_figs", work / "marin_planner", work / "home"
    (root / "web" / "data").mkdir(parents=True)
    (home / "Downloads").mkdir(parents=True)
    script_dir.mkdir()
    (root / "web" / "data" / "pipeline_matrix_100k.json").symlink_to(matrix.resolve())
    for config in sorted(saved_configs.glob("pipeline_config*.json")):
        shutil.copyfile(config, home / "Downloads" / config.name)
    (script_dir / "engine_fast.js").write_text(replace_once(engine.read_text(), BOOTSTRAP_DEFAULT, BOOTSTRAP_FAST))
    root_line = f'const ROOT = "{root}/";'
    (script_dir / "gen_data.js").write_text(replace_once(gen_data.read_text(), ROOT_LINE, root_line))
    return script_dir


def run_planner(script_dir: Path) -> float:
    """Run ``gen_data.js`` with node; seconds taken."""
    env = os.environ | {"HOME": str(script_dir.parent / "home")}
    start = time.monotonic()
    node = ["node", f"--max-old-space-size={NODE_HEAP_MB}", "gen_data.js"]
    subprocess.run(node, cwd=script_dir, env=env, check=True)
    return time.monotonic() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("planner")
    p.add_argument("--gen-data", type=Path, required=True, help="the planner's gen_data.js (layer 2, L2-010)")
    p.add_argument("--engine", type=Path, required=True, help="pipeline_planner/web/engine.js at d3ebceb6bc")
    p.add_argument("--matrix", type=Path, required=True, help="pipeline_matrix_100k.json (layer 2, L2-009)")
    p.add_argument("--saved-configs", type=Path, default=SAVED_CONFIGS)
    p.add_argument("--work", type=Path, default=DEFAULT_WORK)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    inputs = {
        "gen_data.js": sha256_file(args.gen_data),
        "engine.js": sha256_file(args.engine),
        "pipeline_matrix_100k.json (md5, base64)": md5_b64(args.matrix),
    }
    checks = [
        exact("gen_data.js sha256 (layer-2 pin)", inputs["gen_data.js"], GEN_DATA_SHA256),
        exact("engine.js sha256 (d3ebceb6bc)", inputs["engine.js"], ENGINE_SHA256),
        exact("matrix md5 (L2-009)", inputs["pipeline_matrix_100k.json (md5, base64)"], MATRIX_MD5_B64),
    ]
    script_dir = stage(args.work, args.gen_data, args.engine, args.matrix, args.saved_configs)
    seconds = run_planner(script_dir)
    checks.append(same_file("planner_series.json", script_dir / "planner_series.json", SERIES))
    result = FamilyResult(
        "fig3_planner", LABELS, inputs, checks, notes=f"node {NODE_HEAP_MB} MB heap, {seconds:.0f} s, {sys.platform}"
    )
    path = write_result(result, args.out)
    print(f"{result.family}: {result.match.value} {result.counts()} -> {path}")
    return 1 if result.match is Match.DIFF else 0


if __name__ == "__main__":
    raise SystemExit(main())
