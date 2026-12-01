# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``gencur``: render, check and list the paper's artifacts, driven by ``registry.yaml`` and ``claims.yaml``.

    gencur list [--section S] [--kind K]
    gencur env check
    gencur figure|table|text ID [--out DIR] [--check]
    gencur claims [ID] [--section S] [--offline]
    gencur verify [--section S] [--id ID ...] [--offline] [--out DIR] [--report FILE]
    gencur recompute ID --tier 1|2 --dry-run [--family F] [--site FILE]
    gencur launch FAMILY CELL --accelerator tpu|gpu|cpu --output-root DIR [--data-root DIR] [--setup] [--dry-run]

``--registry`` defaults to the nearest ``registry.yaml`` at or above the working directory; ``claims.yaml``
sits next to it. Exit status: 0 when everything is PASS or RECORDED, 1 on any DIFF, 2 on usage errors.
"""

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from generative_curation import harness
from generative_curation.bridge.families import DEFAULT_SITE, load_families, load_site
from generative_curation.bridge.jobs import describe, job_specs
from generative_curation.launch import local
from generative_curation.registry import (
    CLAIMS_FILE,
    SECTIONS,
    TIERS,
    Kind,
    Registry,
    Status,
    find_registry,
    load_claims,
    load_registry,
)
from generative_curation.render.env import environment_pins

DEFAULT_OUT = Path("out")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return args.run(args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gencur", description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, help="registry.yaml (default: nearest at or above the cwd)")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    listing = commands.add_parser("list", help="the registry as a table")
    listing.add_argument("--section", choices=SECTIONS)
    listing.add_argument("--kind", choices=[k.value for k in Kind])
    listing.set_defaults(run=_list)

    env = commands.add_parser("env", help="the render environment").add_subparsers(required=True, metavar="ACTION")
    env.add_parser("check", help="compare this machine with the paper's render pins").set_defaults(run=_env_check)

    for kind in Kind:
        one = commands.add_parser(
            kind.value, help=f"render one {kind.value}" + (" artifact" if kind == Kind.TEXT else "")
        )
        one.add_argument("id", help="the LaTeX label, e.g. fig:cascade")
        one.add_argument("--out", type=Path, help=f"output directory (default: {DEFAULT_OUT}/<id>, with : as -)")
        one.add_argument("--check", action="store_true", help="check the output at its exactness level")
        one.set_defaults(run=_render_one, kind=kind)

    claims = commands.add_parser("claims", help="compute and check the printed claims")
    claims.add_argument("id", nargs="?")
    claims.add_argument("--section", choices=SECTIONS)
    claims.add_argument("--offline", action="store_true", help="refuse network access while computing")
    claims.set_defaults(run=_claims)

    verify = commands.add_parser("verify", help="render and check every selected artifact")
    verify.add_argument("--section", choices=SECTIONS)
    verify.add_argument("--id", action="append", default=[], dest="ids")
    verify.add_argument("--offline", action="store_true", help="refuse network access while rendering")
    verify.add_argument("--out", type=Path, help="keep the renders here (default: a temporary directory)")
    verify.add_argument("--report", type=Path, help="write the results (.json, or a text table)")
    verify.set_defaults(run=_verify)

    recompute = commands.add_parser("recompute", help="recompute an artifact's inputs (Tier 1 or 2)")
    recompute.add_argument("id")
    recompute.add_argument("--tier", type=int, choices=TIERS, required=True)
    recompute.add_argument("--dry-run", action="store_true", help="print the Iris job specs instead of submitting")
    recompute.add_argument("--family", help="only this recompute family (sections/*/configs/<family>.yaml)")
    recompute.add_argument("--site", type=Path, default=DEFAULT_SITE, help="regions, buckets, W&B entity, output root")
    recompute.set_defaults(run=_recompute)

    launch = commands.add_parser("launch", help="run one recompute cell on this machine, without Iris")
    launch.add_argument("family", help="a recompute family (sections/*/configs/<family>.yaml)")
    launch.add_argument("cell", help="one of the family's cells")
    launch.add_argument("--accelerator", type=local.Accelerator, choices=list(local.Accelerator), required=True)
    launch.add_argument("--output-root", required=True, help="local directory or bucket URI for every output")
    launch.add_argument("--data-root", help="replaces the cell region's bucket for inputs (same tokenized/ layout)")
    launch.add_argument("--wandb-mode", help="replace the command's --wandb-mode (e.g. offline_no_sync)")
    launch.add_argument("--gpu-type", default="auto", help="GPU variant name for the resource request")
    launch.add_argument("--gpu-count", type=int, help="GPUs to use (default: every visible device)")
    launch.add_argument("--tpu-type", help="the TPU slice of a TPU host, e.g. v5p-8 (the as-run child assumes v4-8)")
    launch.add_argument("--train-cache", help="a Levanter cache replacing a natural cell's training data (smoke runs)")
    launch.add_argument("--no-validation", action="store_true", help="drop the Paloma/Uncheatable/LIMA validation sets")
    launch.add_argument("--tokenizer", help="a tokenizer with the method's vocabulary, e.g. a public mirror")
    launch.add_argument("--allow-missing-secrets", action="store_true", help="run even if a family secret is unset")
    launch.add_argument("--setup", action="store_true", help="sync the Marin checkout's environment first")
    launch.add_argument("--log", type=Path, help="also write the command's output to this file")
    launch.add_argument("--dry-run", action="store_true", help="print the commands instead of running them")
    launch.add_argument("--site", type=Path, default=DEFAULT_SITE, help="Marin pins, buckets and W&B names")
    launch.set_defaults(run=_launch)
    return parser


def _registry(args: argparse.Namespace) -> Registry:
    return load_registry(args.registry or find_registry(Path.cwd()))


def _list(args: argparse.Namespace) -> int:
    registry = _registry(args)
    kind = None if args.kind is None else Kind(args.kind)
    rows = [
        (a.id, a.kind, a.section, a.expect, str(a.entry), "" if (registry.root / a.entry.path).is_file() else "missing")
        for a in registry.select(section=args.section, kind=kind)
    ]
    print(f"paper {registry.paper.version} (snapshot {registry.paper.snapshot})")
    print(_table(("id", "kind", "section", "expect", "entry", ""), rows))
    return 0


def _env_check(args: argparse.Namespace) -> int:
    pins = environment_pins()
    rows = []
    for pin in pins:
        state = "ok" if pin.ok else ("missing" if pin.found is None else "DIFF")
        rows.append(
            (pin.name, pin.pinned, pin.found or "-", state + ("" if pin.required else " (optional)"), pin.effect)
        )
    print(_table(("pin", "paper", "here", "state", "affects"), rows))
    registry_path = args.registry or _nearest_registry()
    if registry_path is not None:
        _print_affected(load_registry(registry_path), {p.name for p in pins if not p.ok})
    return 0 if all(p.ok for p in pins if p.required) else 1


def _print_affected(registry: Registry, failing: set[str]) -> None:
    host = harness.detect_host(registry.artifacts)
    crop_tools = failing & {"pdfcrop", "ghostscript", "pdfTeX"}
    lines = []
    for artifact in registry.artifacts:
        _, note = harness.effective_expect(artifact, host.missing_fonts)
        if note:
            lines.append(f"  {artifact.id}: {note}")
        if artifact.render is not None and artifact.render.crop and crop_tools:
            lines.append(f"  {artifact.id}: crop wrapper differs ({', '.join(sorted(crop_tools))}); streams unaffected")
    if lines:
        print("\nartifacts affected here:")
        print("\n".join(lines))


def _render_one(args: argparse.Namespace) -> int:
    registry = _registry(args)
    artifact = registry.get(args.id)
    if artifact.kind != args.kind:
        raise SystemExit(f"{artifact.id} is a {artifact.kind}; use `gencur {artifact.kind} {artifact.id}`")
    out_dir = args.out or DEFAULT_OUT / artifact.slug
    issues = harness.problems(registry, artifact)
    if issues:
        print("\n".join(f"{artifact.id}: {issue}" for issue in issues), file=sys.stderr)
        return 1
    values = harness.render(registry, artifact, out_dir)
    for output in artifact.outputs:
        print(out_dir / output.file)
    if not args.check:
        return 0
    host = harness.detect_host([artifact])
    expect, note = harness.effective_expect(artifact, host.missing_fonts)
    checks = harness.check(registry, artifact, out_dir, values, expect, host)
    result = harness.Result(artifact.id, expect, harness.overall(checks, expect), tuple(checks), note)
    print(harness.results_table([result]))
    return 1 if result.status == Status.DIFF else 0


def _claims(args: argparse.Namespace) -> int:
    registry = _registry(args)
    claims = load_claims(registry.root / CLAIMS_FILE)
    if claims.paper != registry.paper:
        raise SystemExit(f"{CLAIMS_FILE} pins paper {claims.paper}, the registry {registry.paper}")
    selected = [claims.get(args.id)] if args.id else [c for c in claims.claims if args.section in (None, c.section)]
    if args.offline:
        with harness.offline():
            results = harness.verify_claims(claims, selected)
    else:
        results = harness.verify_claims(claims, selected)
    print(harness.results_table(results) if results else "no claims selected")
    return _exit_status(results)


def _verify(args: argparse.Namespace) -> int:
    registry = _registry(args)
    artifacts = registry.select(section=args.section, ids=args.ids)
    host = harness.detect_host(artifacts)
    with tempfile.TemporaryDirectory() as scratch:
        out_dir = args.out or Path(scratch)
        if args.offline:
            with harness.offline():
                results = harness.verify(registry, artifacts, out_dir, host)
        else:
            results = harness.verify(registry, artifacts, out_dir, host)
    print(f"paper {registry.paper.version} (snapshot {registry.paper.snapshot}): {len(results)} artifacts")
    print(harness.results_table(results))
    if args.report:
        harness.write_report(results, args.report)
    return _exit_status(results)


def _recompute(args: argparse.Namespace) -> int:
    registry = _registry(args)
    artifact = registry.get(args.id)
    plan = artifact.recompute(args.tier)
    if plan is None:
        raise SystemExit(f"{artifact.id} has no tier {args.tier} recompute in the registry")
    print(f"{artifact.id} tier {args.tier}: {plan.what}")
    if plan.command:
        print(f"  command: {plan.command}")
    print(f"  compute: {plan.compute or '(not estimated)'}")
    site = load_site(args.site)
    families = [
        f
        for f in load_families(registry.root)
        if f.tier == args.tier and artifact.id in f.artifacts and args.family in (None, f.name)
    ]
    if not families and not plan.command:
        print("  no recompute family names this artifact at this tier")
    for family in families:
        print()
        print(describe(family, job_specs(family, site, artifact.id), site, registry.root))
    if args.dry_run:
        return 0
    print("submitting is not wired in; run the printed commands from the repo root", file=sys.stderr)
    return 2


def _launch(args: argparse.Namespace) -> int:
    root = (args.registry or find_registry(Path.cwd())).parent
    families = {f.name: f for f in load_families(root)}
    if args.family not in families:
        raise SystemExit(f"no recompute family {args.family!r}")
    run = local.local_run(
        families[args.family],
        load_site(args.site),
        root,
        args.cell,
        accelerator=args.accelerator,
        output_root=args.output_root,
        data_root=args.data_root,
        wandb_mode=args.wandb_mode,
        gpu_type=args.gpu_type,
        gpu_count=args.gpu_count,
        tpu_type=args.tpu_type,
        train_cache=args.train_cache,
        validation=not args.no_validation,
        tokenizer=args.tokenizer,
    )
    print(local.describe(run))
    if args.dry_run:
        return 0
    return local.execute(run, setup=args.setup, log=args.log, allow_missing_secrets=args.allow_missing_secrets)


def _exit_status(results: Sequence[harness.Result]) -> int:
    return 1 if any(r.status == Status.DIFF for r in results) else 0


def _nearest_registry() -> Path | None:
    try:
        return find_registry(Path.cwd())
    except FileNotFoundError:
        return None


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    cells = [[str(c) for c in header], *[[str(c) for c in row] for row in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in cells)


if __name__ == "__main__":
    sys.exit(main())
