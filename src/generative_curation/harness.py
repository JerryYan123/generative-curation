# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render registry artifacts and check them at their exactness level.

An artifact's entry (``path/to/module.py:function``) takes an output directory, writes the files its
registry entry lists, and may return computed values for its printed cells. ``render`` calls it inside
the paper's render environment, ``check`` compares the result with the pinned references, and ``verify``
does both for a selection. A claim's entry takes no arguments and returns its values. Every result is
PASS (at the expected level), RECORDED (carried as data) or DIFF.

Two facts about the machine lower what can be checked, and both are explicit in ``Host``: an artifact drawn
with a font this machine lacks drops to ``values``, and a file whose bytes differ only because this machine
compresses PDFs or PNGs with another zlib build passes ``byte`` when its decoded content equals the
reference file (PDF streams, Info and /ID; PNG pixels and text chunks).
"""

import hashlib
import importlib.util
import json
import socket
import sys
import tempfile
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from generative_curation.cache import verify_inputs
from generative_curation.provenance import verify_vendored
from generative_curation.registry import (
    Artifact,
    Claim,
    ClaimSet,
    EntryRef,
    Expect,
    Output,
    Printed,
    Registry,
    RenderSpec,
    Status,
)
from generative_curation.render.env import Compression, compression, paper_render
from generative_curation.render.fonts import unavailable_fonts
from generative_curation.verify.byte import byte_diff, md5_file
from generative_curation.verify.raster import compare_images, compare_pdf_pages, pdftoppm_available, same_image
from generative_curation.verify.stream import (
    compare_streams,
    describe_difference,
    equal_except_compression,
    info_values,
)
from generative_curation.verify.values import format_value, parse_format, rounding_margin

Values = Mapping[str, float]
_FILE_LEVELS = (Expect.BYTE, Expect.STREAM, Expect.COPY)


@dataclass(frozen=True)
class Check:
    """The outcome for one output file or one printed value."""

    name: str
    status: Status
    detail: str


@dataclass(frozen=True)
class Result:
    id: str
    expect: Expect  # the level checked: below the registry's when this machine lacks a pinned font
    status: Status
    checks: tuple[Check, ...]
    note: str


@dataclass(frozen=True)
class Host:
    """What this machine lacks of the paper machine's render environment."""

    missing_fonts: frozenset[str]
    compression: Compression


class NetworkDisabled(OSError):
    """Raised for any network connection attempted under ``offline()``."""


def detect_host(artifacts: Sequence[Artifact]) -> Host:
    fonts = {font for a in artifacts if a.render for font in a.render.fonts}
    return Host(missing_fonts=frozenset(unavailable_fonts(fonts)), compression=compression())


def load_entry(root: Path, entry: EntryRef) -> Callable:
    """Import ``entry``'s module by path (once per file) and return its function."""
    path = (root / entry.path).resolve()
    name = "gencur_entry_" + hashlib.sha1(str(path).encode()).hexdigest()[:16]
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return getattr(module, entry.function)


def problems(registry: Registry, artifact: Artifact) -> list[str]:
    """Why ``artifact`` cannot be checked as registered: missing or modified entry, inputs, code or references."""
    issues = []
    if not (registry.root / artifact.entry.path).is_file():
        issues.append(f"entry {artifact.entry} not found")
    issues += [f"input {p.path}: {p.message}" for p in verify_inputs(registry.root, artifact.inputs)]
    issues += [f"vendored {p.path}: {p.message}" for p in verify_vendored(registry.root, artifact.vendored)]
    for output in artifact.outputs:
        if output.reference is None:
            continue
        reference = registry.root / output.reference
        if not reference.is_file():
            issues.append(f"reference {output.reference} not found")
        elif md5_file(reference) != output.md5:
            issues.append(f"reference {output.reference} does not match its pinned md5 {output.md5}")
        elif reference.suffix == ".pdf" and artifact.render is not None:
            issues += _date_issues(artifact.render, reference)
    return issues


def _date_issues(spec: RenderSpec, reference: Path) -> list[str]:
    """Pinned PDF dates must be strings the paper's file prints (a crop wrapper also carries its figure's)."""
    printed = info_values(reference.read_bytes())
    return [
        f"render.{field} {value!r} is not among the {key} strings of {reference.name}: {printed.get(key, [])}"
        for field, key, value in (
            ("creation_date", "CreationDate", spec.creation_date),
            ("mod_date", "ModDate", spec.mod_date),
        )
        if value is not None and value not in printed.get(key, [])
    ]


def render(registry: Registry, artifact: Artifact, out_dir: Path) -> Values | None:
    """Run ``artifact``'s entry into ``out_dir``, inside the paper's render environment for figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    function = load_entry(registry.root, artifact.entry)
    if artifact.render is None:
        return function(out_dir)
    with paper_render(artifact.render):
        return function(out_dir)


def effective_expect(artifact: Artifact, missing_fonts: frozenset[str]) -> tuple[Expect, str]:
    """The level this machine can check, and why it is lower than the registry's when it is."""
    if artifact.render is None or artifact.expect not in (Expect.BYTE, Expect.STREAM):
        return artifact.expect, ""
    lacking = sorted(set(artifact.render.fonts) & missing_fonts)
    if not lacking:
        return artifact.expect, ""
    return Expect.VALUES, f"{artifact.expect} needs {', '.join(lacking)}, unavailable here; checked values only"


def check(
    registry: Registry, artifact: Artifact, out_dir: Path, values: Values | None, expect: Expect, host: Host
) -> list[Check]:
    checks = []
    if expect in _FILE_LEVELS:
        checks += [_check_output(registry.root, o, out_dir / o.file, expect, host) for o in artifact.outputs]
    return checks + check_printed(artifact.printed, values)


def check_printed(printed: Sequence[Printed], values: Values | None) -> list[Check]:
    """Compare each computed value with its printed text under the cell's rounding rule."""
    checks = []
    for cell in printed:
        if cell.recorded is not None:
            checks.append(Check(cell.key, Status.RECORDED, f"{cell.text} (recorded: {cell.recorded})"))
            continue
        if values is None or cell.key not in values:
            checks.append(Check(cell.key, Status.DIFF, f"printed {cell.text}; the entry computed no value"))
            continue
        value = values[cell.key]
        fmt = parse_format(cell.text)
        shown = format_value(value, fmt, cell.rule, cell.via)
        margin = "" if fmt.scientific else f", {rounding_margin(value, fmt.decimals):.1e} from a rounding boundary"
        status = Status.PASS if shown == cell.text else Status.DIFF
        checks.append(Check(cell.key, status, f"{value!r} prints {shown} ({cell.rule}; paper {cell.text}{margin})"))
    return checks


def overall(checks: Sequence[Check], expect: Expect) -> Status:
    if not checks or any(c.status == Status.DIFF for c in checks):
        return Status.DIFF
    if expect == Expect.RECORDED or any(c.status == Status.RECORDED for c in checks):
        return Status.RECORDED
    return Status.PASS


def verify(registry: Registry, artifacts: Sequence[Artifact], out_dir: Path, host: Host) -> list[Result]:
    """Render and check each artifact. A failing render is reported as DIFF and the rest still run."""
    results = []
    for artifact in artifacts:
        expect, note = effective_expect(artifact, host.missing_fonts)
        issues = problems(registry, artifact)
        if issues:
            results.append(Result(artifact.id, expect, Status.DIFF, (), "; ".join(issues)))
            continue
        target = out_dir / artifact.slug
        try:
            values = render(registry, artifact, target)
        except Exception as error:  # report it as this artifact's DIFF and keep verifying the others
            traceback.print_exc()
            results.append(Result(artifact.id, expect, Status.DIFF, (), f"render failed: {error!r}"))
            continue
        checks = check(registry, artifact, target, values, expect, host)
        results.append(Result(artifact.id, expect, overall(checks, expect), tuple(checks), note))
    return results


def verify_claims(claims: ClaimSet, selected: Sequence[Claim]) -> list[Result]:
    results = []
    for claim in selected:
        if claim.entry is not None and not (claims.root / claim.entry.path).is_file():
            results.append(Result(claim.id, claim.expect, Status.DIFF, (), f"entry {claim.entry} not found"))
            continue
        try:
            values = None if claim.entry is None else load_entry(claims.root, claim.entry)()
        except Exception as error:  # report it as this claim's DIFF and keep checking the others
            traceback.print_exc()
            results.append(Result(claim.id, claim.expect, Status.DIFF, (), f"entry failed: {error!r}"))
            continue
        checks = check_printed(claim.printed, values)
        results.append(Result(claim.id, claim.expect, overall(checks, claim.expect), tuple(checks), ""))
    return results


@contextmanager
def offline() -> Iterator[None]:
    """Refuse every network connection for the duration; Unix-domain sockets still work."""
    saved = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
    connect, connect_ex = saved[0], saved[1]

    def refuse(*_args, **_kwargs):
        raise NetworkDisabled("network access is disabled (--offline)")

    def guarded(original):
        def attempt(sock, address):
            if sock.family == socket.AF_UNIX:
                return original(sock, address)
            refuse()

        return attempt

    socket.socket.connect, socket.socket.connect_ex = guarded(connect), guarded(connect_ex)
    socket.create_connection, socket.getaddrinfo = refuse, refuse
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo = saved


def results_table(results: Sequence[Result]) -> str:
    """One line per result, then one indented line per check."""
    lines = []
    width = max((len(r.id) for r in results), default=2)
    for result in results:
        lines.append(f"{result.id:<{width}}  {result.status:<8}  {result.expect:<8}  {result.note}".rstrip())
        for c in result.checks:
            lines.append(f"{'':<{width}}    {c.status:<8}  {c.name}: {c.detail}")
    return "\n".join(lines)


def write_report(results: Sequence[Result], path: Path) -> None:
    """A JSON report for ``.json`` paths, else the text table."""
    if path.suffix == ".json":
        path.write_text(json.dumps([asdict(r) for r in results], indent=1) + "\n")
    else:
        path.write_text(results_table(results) + "\n")


def _check_output(root: Path, output: Output, path: Path, expect: Expect, host: Host) -> Check:
    if not path.is_file():
        return Check(output.file, Status.DIFF, "not written")
    actual = md5_file(path)
    if actual == output.md5:
        return Check(output.file, Status.PASS, f"md5 {actual}")
    reference = None if output.reference is None else root / output.reference
    if expect == Expect.STREAM:
        return _check_drawing(output.file, path, reference)
    mismatch = f"md5 {actual}, pinned {output.md5}"
    if expect == Expect.BYTE and _compressed_differently(path, host.compression):
        if reference is None:
            return Check(
                output.file,
                Status.DIFF,
                f"{mismatch}; this machine compresses {path.suffix} files with "
                "another zlib build, and checking the decoded content needs the reference file",
            )
        if _same_decoded(path, reference):
            return Check(
                output.file,
                Status.PASS,
                f"{mismatch}: this machine compresses {path.suffix} files with "
                "another zlib build; the decoded content equals the reference",
            )
    return Check(output.file, Status.DIFF, "; ".join([mismatch, *_diagnose(path, reference)]))


def _check_drawing(name: str, path: Path, reference: Path) -> Check:
    """Stream level: a PDF's decoded streams occur in the reference; a PNG's pixels equal it."""
    if path.suffix == ".png":
        diff = compare_images(path, reference)
        return Check(name, Status.PASS if diff.identical else Status.DIFF, diff.describe())
    comparison = compare_streams(path.read_bytes(), reference.read_bytes())
    return Check(name, Status.PASS if comparison.contained else Status.DIFF, comparison.describe())


def _compressed_differently(path: Path, machine: Compression) -> bool:
    return {".pdf": not machine.pdf, ".png": not machine.png}.get(path.suffix, False)


def _same_decoded(path: Path, reference: Path) -> bool:
    if path.suffix == ".pdf":
        return equal_except_compression(path.read_bytes(), reference.read_bytes())
    return same_image(path, reference)


def _diagnose(path: Path, reference: Path | None) -> list[str]:
    """How a file that failed its md5 differs from the paper's file."""
    if reference is None:
        return ["no reference file in the repo to compare against"]
    notes = [byte_diff(path.read_bytes(), reference.read_bytes()).describe()]
    if path.suffix == ".pdf":
        notes += describe_difference(path.read_bytes(), reference.read_bytes())
        if pdftoppm_available():
            with tempfile.TemporaryDirectory() as work:
                notes.append("page raster: " + compare_pdf_pages(path, reference, Path(work)).describe())
    elif path.suffix == ".png":
        notes.append(compare_images(path, reference).describe())
    return notes
