# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Schema and loader for ``registry.yaml`` (figures, tables, text artifacts) and ``claims.yaml`` (claims).

Each section keeps its own entries in ``sections/<section>/registry.yaml`` and ``sections/<section>/claims.yaml``;
the root files hold the ``paper`` block and are merged with the section files in paper order. Every path in any
of these files is relative to the root file's directory. Artifacts are keyed by their LaTeX
label (``fig:cascade``), never by number, because revisions renumber figures, tables and appendices. The
``paper`` block names the paper version and the export snapshot the reference hashes come from: re-pinning
to a newer export changes ``paper`` and the ``md5`` of each changed output, nothing else. Loading is strict,
so an unknown key or value is an error and this module stays the single definition of what an entry may say.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import yaml

from generative_curation.verify.values import Rounding

REGISTRY_FILE = "registry.yaml"
CLAIMS_FILE = "claims.yaml"
SECTIONS_DIR = "sections"
SECTIONS = (
    "sec1_intro",
    "sec3_gc_llm",
    "sec4_gc_cascade",
    "sec5_pretraining",
    "sec6_analyses",
    "app_natural_mix",
    "app_ablations",
    "app_alt_baselines",
    "app_domain_cpt",
    "app_budget_aware",
)
FONTS = ("DejaVu Sans", "Arial")
DEVICE_PIXEL_RATIOS = (1, 2)
TIERS = (1, 2)

# A LaTeX label (fig:main-results) or, for an artifact without one, a name of the same shape.
_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")
_MD5_RE = re.compile(r"^[0-9a-f]{32}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# matplotlib's own format: a naive local time with the zone offset, e.g. D:20260925000321-07'00'.
_PDF_DATE_RE = re.compile(r"^D:\d{14}(Z|[+-]\d{2}'\d{2}')$")
_ENTRY_RE = re.compile(r"^(?P<path>[\w./-]+\.py):(?P<function>[A-Za-z_]\w*)$")


class RegistryError(ValueError):
    """A registry or claims file does not match the schema."""


class Kind(StrEnum):
    FIGURE = "figure"
    TABLE = "table"
    TEXT = "text"


class Expect(StrEnum):
    """How exactly an artifact reproduces."""

    BYTE = "byte"  # the file's md5 equals the paper's file
    STREAM = "stream"  # every decoded PDF stream occurs in the paper's file
    VALUES = "values"  # printed values equal the computed ones under the paper's rounding rule
    COPY = "copy"  # a static asset shipped as is, md5-checked
    RECORDED = "recorded"  # carried as data: the generator or its input is lost


class Status(StrEnum):
    PASS = "PASS"
    RECORDED = "RECORDED"
    DIFF = "DIFF"


class ClaimKind(StrEnum):
    """Where a claim's number comes from."""

    EX = "EX"  # exact from the cache
    AR = "AR"  # arithmetic on another artifact
    CF = "CF"  # a configuration constant
    ST = "ST"  # a count from a manifest
    VI = "VI"  # a visual predicate over a figure
    CI = "CI"  # cited from other work
    DV = "DV"  # derivable, or recorded because its generator is lost
    UK = "UK"  # unknown origin


@dataclass(frozen=True)
class Paper:
    version: str
    snapshot: str


@dataclass(frozen=True)
class EntryRef:
    """``path/to/module.py:function``; the function renders into an output directory."""

    path: str
    function: str

    def __str__(self) -> str:
        return f"{self.path}:{self.function}"


@dataclass(frozen=True)
class RenderSpec:
    """The paper machine's drawing environment for one figure."""

    dpr: int  # device-pixel ratio of the display the figure was drawn on (2 = Retina)
    creation_date: str | None  # PDF /CreationDate, verbatim
    mod_date: str | None  # PDF /ModDate, verbatim
    crop: bool  # the paper's file is a pdfcrop wrapper
    fonts: tuple[str, ...]


@dataclass(frozen=True)
class Output:
    """One file an entry writes, pinned by the md5 of the paper's own file."""

    file: str
    md5: str
    reference: str | None  # the paper's file in the repo; None when only its hash is pinned


@dataclass(frozen=True)
class Vendored:
    """An as-paper file shipped byte for byte."""

    path: str
    sha256: str
    origin: str


@dataclass(frozen=True)
class Recompute:
    what: str
    command: str | None
    compute: str | None


@dataclass(frozen=True)
class Printed:
    """One printed value. ``recorded`` (the evidence) replaces ``rule`` when the value is carried as data."""

    key: str
    text: str
    rule: Rounding | None
    via: int | None  # intermediate decimals, for Rounding.DOUBLE only
    recorded: str | None


@dataclass(frozen=True)
class Artifact:
    id: str  # the LaTeX label
    kind: Kind
    title: str
    section: str
    paper_file: str | None
    entry: EntryRef
    expect: Expect
    render: RenderSpec | None
    outputs: tuple[Output, ...]
    inputs: tuple[str, ...]
    vendored: tuple[Vendored, ...]
    printed: tuple[Printed, ...]
    tier1: Recompute | None
    tier2: Recompute | None

    @property
    def slug(self) -> str:
        """The id as a file name (``fig:cascade`` -> ``fig-cascade``)."""
        return self.id.replace(":", "-")

    def recompute(self, tier: int) -> Recompute | None:
        return {1: self.tier1, 2: self.tier2}[tier]


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    section: str
    kind: ClaimKind
    expect: Expect  # VALUES or RECORDED
    entry: EntryRef | None  # returns {key: value}; None when every printed value is recorded
    printed: tuple[Printed, ...]
    evidence: str


@dataclass(frozen=True)
class Registry:
    root: Path
    paper: Paper
    artifacts: tuple[Artifact, ...]

    def get(self, artifact_id: str) -> Artifact:
        for artifact in self.artifacts:
            if artifact.id == artifact_id:
                return artifact
        raise KeyError(f"no artifact {artifact_id!r} in {self.root / REGISTRY_FILE}")

    def select(self, *, section: str | None = None, ids: Iterable[str] = (), kind: Kind | None = None):
        """Artifacts matching every given filter, in registry order."""
        wanted = set(ids)
        for artifact_id in wanted:
            self.get(artifact_id)
        return tuple(
            a
            for a in self.artifacts
            if (section is None or a.section == section)
            and (not wanted or a.id in wanted)
            and (kind is None or a.kind == kind)
        )


@dataclass(frozen=True)
class ClaimSet:
    root: Path
    paper: Paper
    claims: tuple[Claim, ...]

    def get(self, claim_id: str) -> Claim:
        for claim in self.claims:
            if claim.id == claim_id:
                return claim
        raise KeyError(f"no claim {claim_id!r} in {self.root / CLAIMS_FILE}")


def find_registry(start: Path) -> Path:
    """The nearest ``registry.yaml`` at or above ``start``."""
    for directory in (start, *start.parents):
        candidate = directory / REGISTRY_FILE
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no {REGISTRY_FILE} at or above {start}; pass --registry")


def load_registry(path: Path) -> Registry:
    """The root ``registry.yaml`` merged with every ``sections/<section>/registry.yaml``."""
    top = _fields(_load_yaml(path), str(path), required=("paper", "artifacts"))
    artifacts = _merged(path, top["artifacts"], "artifacts", _artifact)
    _unique((a.id for a in artifacts), str(path))
    return Registry(root=path.parent, paper=_paper(top["paper"], f"{path}: paper"), artifacts=artifacts)


def load_claims(path: Path) -> ClaimSet:
    """The root ``claims.yaml`` merged with every ``sections/<section>/claims.yaml``."""
    top = _fields(_load_yaml(path), str(path), required=("paper", "claims"))
    claims = _merged(path, top["claims"], "claims", _claim)
    _unique((c.id for c in claims), str(path))
    return ClaimSet(root=path.parent, paper=_paper(top["paper"], f"{path}: paper"), claims=claims)


class _Sectioned(Protocol):
    section: str


def _merged[T: _Sectioned](path: Path, root_items: Any, key: str, parse: Callable[[Any, str], T]) -> tuple[T, ...]:
    """Entries of the root file, then of each section's file of the same name, in ``SECTIONS`` order."""
    merged = [parse(item, f"{path}: {key}[{i}]") for i, item in enumerate(_list(root_items, str(path)))]
    for section in SECTIONS:
        part = path.parent / SECTIONS_DIR / section / path.name
        if not part.is_file():
            continue
        raw = _fields(_load_yaml(part), str(part), required=(key,))
        for i, item in enumerate(_list(raw[key], str(part))):
            where = f"{part}: {key}[{i}]"
            entry = parse(item, where)
            if entry.section != section:
                raise RegistryError(f"{where}: section {entry.section!r} is filed under sections/{section}/")
            merged.append(entry)
    return tuple(merged)


def _load_yaml(path: Path) -> Any:
    with path.open() as fh:
        return yaml.safe_load(fh)


def _paper(raw: Any, where: str) -> Paper:
    f = _fields(raw, where, required=("version", "snapshot"))
    return Paper(version=_str(f["version"], f"{where}.version"), snapshot=_str(f["snapshot"], f"{where}.snapshot"))


def _artifact(raw: Any, where: str) -> Artifact:
    f = _fields(
        raw,
        where,
        required=("id", "kind", "title", "section", "entry", "expect", "outputs"),
        optional=("paper_file", "render", "inputs", "vendored", "printed", "tier1", "tier2"),
    )
    artifact_id = _identifier(f["id"], f"{where}.id")
    where = f"{where} ({artifact_id})"
    kind = _enum(Kind, f["kind"], f"{where}.kind")
    expect = _enum(Expect, f["expect"], f"{where}.expect")
    render = _render(f["render"], f"{where}.render") if "render" in f else None
    outputs = tuple(_output(o, f"{where}.outputs[{i}]") for i, o in enumerate(_list(f["outputs"], f"{where}.outputs")))
    printed = tuple(_printed(p, f"{where}.printed[{i}]") for i, p in enumerate(_list(f.get("printed", []), where)))
    if kind == Kind.FIGURE and render is None:
        raise RegistryError(f"{where}: a figure needs a render block")
    if expect in (Expect.BYTE, Expect.STREAM, Expect.COPY) and not outputs:
        raise RegistryError(f"{where}: expect {expect} needs at least one output")
    if expect == Expect.STREAM and any(o.reference is None for o in outputs):
        raise RegistryError(f"{where}: expect stream compares against the reference file; every output needs one")
    if expect == Expect.VALUES and not printed:
        raise RegistryError(f"{where}: expect values needs printed values")
    if expect == Expect.RECORDED and (not printed or any(p.recorded is None for p in printed)):
        raise RegistryError(f"{where}: expect recorded carries its printed values, each with `recorded` evidence")
    _unique((o.file for o in outputs), f"{where}.outputs")
    _unique((p.key for p in printed), f"{where}.printed")
    return Artifact(
        id=artifact_id,
        kind=kind,
        title=_str(f["title"], f"{where}.title"),
        section=_section(f["section"], f"{where}.section"),
        paper_file=_optional_str(f.get("paper_file"), f"{where}.paper_file"),
        entry=_entry(f["entry"], f"{where}.entry"),
        expect=expect,
        render=render,
        outputs=outputs,
        inputs=tuple(_str(p, f"{where}.inputs") for p in _list(f.get("inputs", []), f"{where}.inputs")),
        vendored=tuple(
            _vendored(v, f"{where}.vendored[{i}]") for i, v in enumerate(_list(f.get("vendored", []), where))
        ),
        printed=printed,
        tier1=_recompute(f["tier1"], f"{where}.tier1") if "tier1" in f else None,
        tier2=_recompute(f["tier2"], f"{where}.tier2") if "tier2" in f else None,
    )


def _claim(raw: Any, where: str) -> Claim:
    f = _fields(
        raw, where, required=("id", "text", "section", "kind", "expect", "printed", "evidence"), optional=("entry",)
    )
    claim_id = _identifier(f["id"], f"{where}.id")
    where = f"{where} ({claim_id})"
    expect = _enum(Expect, f["expect"], f"{where}.expect")
    printed = tuple(_printed(p, f"{where}.printed[{i}]") for i, p in enumerate(_list(f["printed"], where)))
    entry = _entry(f["entry"], f"{where}.entry") if "entry" in f else None
    if not printed:
        raise RegistryError(f"{where}: a claim needs at least one printed value")
    if expect == Expect.VALUES and entry is None:
        raise RegistryError(f"{where}: expect values needs an entry that computes the values")
    if expect == Expect.RECORDED and (entry is not None or any(p.recorded is None for p in printed)):
        raise RegistryError(f"{where}: expect recorded takes no entry, and every printed value carries `recorded`")
    if expect not in (Expect.VALUES, Expect.RECORDED):
        raise RegistryError(f"{where}: a claim's expect is values or recorded, not {expect}")
    _unique((p.key for p in printed), f"{where}.printed")
    return Claim(
        id=claim_id,
        text=_str(f["text"], f"{where}.text"),
        section=_section(f["section"], f"{where}.section"),
        kind=_enum(ClaimKind, f["kind"], f"{where}.kind"),
        expect=expect,
        entry=entry,
        printed=printed,
        evidence=_str(f["evidence"], f"{where}.evidence"),
    )


def _render(raw: Any, where: str) -> RenderSpec:
    f = _fields(raw, where, required=("dpr", "fonts"), optional=("creation_date", "mod_date", "crop"))
    dpr = f["dpr"]
    if dpr not in DEVICE_PIXEL_RATIOS or isinstance(dpr, bool):
        raise RegistryError(f"{where}.dpr: {dpr!r} is not one of {DEVICE_PIXEL_RATIOS}")
    fonts = tuple(_str(font, f"{where}.fonts") for font in _list(f["fonts"], f"{where}.fonts"))
    unknown = [font for font in fonts if font not in FONTS]
    if unknown or not fonts:
        raise RegistryError(f"{where}.fonts: {list(fonts)} must be a non-empty subset of {list(FONTS)}")
    crop = f.get("crop", False)
    if not isinstance(crop, bool):
        raise RegistryError(f"{where}.crop: expected true or false, got {crop!r}")
    return RenderSpec(
        dpr=dpr,
        creation_date=_pdf_date(f.get("creation_date"), f"{where}.creation_date"),
        mod_date=_pdf_date(f.get("mod_date"), f"{where}.mod_date"),
        crop=crop,
        fonts=fonts,
    )


def _output(raw: Any, where: str) -> Output:
    f = _fields(raw, where, required=("file", "md5"), optional=("reference",))
    return Output(
        file=_str(f["file"], f"{where}.file"),
        md5=_hex(f["md5"], _MD5_RE, f"{where}.md5"),
        reference=_optional_str(f.get("reference"), f"{where}.reference"),
    )


def _vendored(raw: Any, where: str) -> Vendored:
    f = _fields(raw, where, required=("path", "sha256", "origin"))
    return Vendored(
        path=_str(f["path"], f"{where}.path"),
        sha256=_hex(f["sha256"], _SHA256_RE, f"{where}.sha256"),
        origin=_str(f["origin"], f"{where}.origin"),
    )


def _recompute(raw: Any, where: str) -> Recompute:
    f = _fields(raw, where, required=("what",), optional=("command", "compute"))
    return Recompute(
        what=_str(f["what"], f"{where}.what"),
        command=_optional_str(f.get("command"), f"{where}.command"),
        compute=_optional_str(f.get("compute"), f"{where}.compute"),
    )


def _printed(raw: Any, where: str) -> Printed:
    f = _fields(raw, where, required=("key", "text"), optional=("rule", "via", "recorded"))
    rule = _enum(Rounding, f["rule"], f"{where}.rule") if "rule" in f else None
    recorded = _optional_str(f.get("recorded"), f"{where}.recorded")
    via = f.get("via")
    if (rule is None) == (recorded is None):
        raise RegistryError(f"{where}: give exactly one of `rule` (computed) or `recorded` (carried as data)")
    if (rule == Rounding.DOUBLE) != (via is not None):
        raise RegistryError(f"{where}: `via` (the intermediate decimals) goes with rule double, and only with it")
    if via is not None and (not isinstance(via, int) or isinstance(via, bool) or via < 0):
        raise RegistryError(f"{where}.via: expected a non-negative integer, got {via!r}")
    return Printed(
        key=_str(f["key"], f"{where}.key"), text=_str(f["text"], f"{where}.text"), rule=rule, via=via, recorded=recorded
    )


def _entry(raw: Any, where: str) -> EntryRef:
    match = _ENTRY_RE.match(_str(raw, where))
    if match is None:
        raise RegistryError(f"{where}: {raw!r} is not of the form path/to/module.py:function")
    return EntryRef(path=match["path"], function=match["function"])


def _section(raw: Any, where: str) -> str:
    section = _str(raw, where)
    if section not in SECTIONS:
        raise RegistryError(f"{where}: {section!r} is not one of {list(SECTIONS)}")
    return section


def _pdf_date(raw: Any, where: str) -> str | None:
    if raw is None:
        return None
    text = _str(raw, where)
    if not _PDF_DATE_RE.match(text):
        raise RegistryError(f"{where}: {text!r} is not a PDF date such as D:20260925000321-07'00'")
    return text


def _fields(raw: Any, where: str, *, required: Iterable[str], optional: Iterable[str] = ()) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise RegistryError(f"{where}: expected a mapping, got {type(raw).__name__}")
    required, optional = set(required), set(optional)
    unknown = sorted(set(raw) - required - optional)
    if unknown:
        raise RegistryError(f"{where}: unknown keys {unknown}")
    missing = sorted(required - set(raw))
    if missing:
        raise RegistryError(f"{where}: missing keys {missing}")
    return dict(raw)


def _list(raw: Any, where: str) -> list[Any]:
    if not isinstance(raw, list):
        raise RegistryError(f"{where}: expected a list, got {type(raw).__name__}")
    return raw


def _str(raw: Any, where: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise RegistryError(f"{where}: expected a non-empty string, got {raw!r} (quote values YAML would retype)")
    return raw


def _optional_str(raw: Any, where: str) -> str | None:
    return None if raw is None else _str(raw, where)


def _identifier(raw: Any, where: str) -> str:
    text = _str(raw, where)
    if not _ID_RE.match(text):
        raise RegistryError(f"{where}: {text!r} is not a label (letters, digits and _ . : -)")
    return text


def _hex(raw: Any, pattern: re.Pattern[str], where: str) -> str:
    text = _str(raw, where)
    if not pattern.match(text):
        raise RegistryError(f"{where}: {text!r} is not a lowercase hex digest of the right length")
    return text


def _enum[E: StrEnum](enum: type[E], raw: Any, where: str) -> E:
    try:
        return enum(raw)
    except ValueError:
        raise RegistryError(f"{where}: {raw!r} is not one of {[e.value for e in enum]}") from None


def _unique(values: Iterable[str], where: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise RegistryError(f"{where}: duplicate {value!r}")
        seen.add(value)
