# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 3 appendix text: the judge prompts (A), the distillation recipe (B) and the final specs (D).

Appendix A and D are generated: each prompt box is filled from the as-run source it reproduces, into the
appendix's hand-written LaTeX (``templates/``), whose ``%%GENCUR:<key>%%`` lines mark where each box body goes.
The judge boxes come from the vendored DSPy signatures; the spec boxes from the vendored curator's prompt files
and single-spec rules, printed with four glyphs spelled in ASCII for pdflatex. Appendix C is shipped as printed.
"""

import re
import shutil
from collections.abc import Mapping
from pathlib import Path

from generative_curation.curator import asrun
from generative_curation.judges import prompt_box as judge_prompts

HERE = Path(__file__).parent
TEMPLATES = HERE / "templates"
VENDORED = HERE / "vendored"
PLACEHOLDER_RE = re.compile(r"%%GENCUR:(?P<key>[a-z_]+)%%")
# (vendored judge file, DSPy signature class) for each box of Appendix A, in print order.
JUDGE_BOXES = {
    "content_preservation": ("content_preservation.py", "CheckContentPreservation"),
    "spec_adherence": ("spec_adherence.py", "CheckSpecAdherence"),
    "hallucination": ("hallucination.py", "CheckHallucinationCandidates"),
}
# Appendix D prints these glyphs of the prompt files in ASCII; every other character is verbatim.
SPEC_PRINT_GLYPHS = {"—": "--", "–": "-", "→": "->", "…": "..."}
# Appendix D.1 boxes: the filter and first-chunk extraction prompts of llm_pipeline_v1_1.
PIPELINE_PROMPTS = {"filter": "two_stage/filter.txt", "extraction": "two_stage/mdx_head_d5.txt"}


def judges(out_dir: Path) -> None:
    """Write ``judges.tex`` with each box filled from its judge's signature."""
    boxes = {
        key: judge_prompts.prompt_box(judge_prompts.read_signature(judge_prompts.VENDORED / file, signature))
        for key, (file, signature) in JUDGE_BOXES.items()
    }
    _write(out_dir / "judges.tex", fill_template((TEMPLATES / "judges.tex").read_text(encoding="utf-8"), boxes))


def specs(out_dir: Path) -> None:
    """Write ``specs.tex`` with the two pipeline prompts (D.1) and the three single specs (D.2)."""
    single_specs = asrun.extraction_specs()
    sources = {key: (asrun.PROMPTS_DIR / path).read_text(encoding="utf-8") for key, path in PIPELINE_PROMPTS.items()}
    sources |= {
        "high_quality": single_specs._HIGH_QUALITY_RULES,
        "med_quality": single_specs._MED_QUALITY_RULES,
        "low_quality": single_specs._LOW_QUALITY_RULES,
    }
    boxes = {key: printed_spec(text) for key, text in sources.items()}
    _write(out_dir / "specs.tex", fill_template((TEMPLATES / "specs.tex").read_text(encoding="utf-8"), boxes))


def distillation(out_dir: Path) -> None:
    """Write Appendix C as printed."""
    shutil.copyfile(VENDORED / "distillation.tex", out_dir / "distillation.tex")


def printed_spec(text: str) -> str:
    """A spec as an Appendix D listing prints it: the four ASCII spellings, no trailing newline."""
    for glyph, ascii_text in SPEC_PRINT_GLYPHS.items():
        text = text.replace(glyph, ascii_text)
    return text.rstrip("\n")


def fill_template(template: str, parts: Mapping[str, str]) -> str:
    """Replace each ``%%GENCUR:<key>%%`` with ``parts[key]``; every key must have exactly one placeholder."""
    keys = [match["key"] for match in PLACEHOLDER_RE.finditer(template)]
    if sorted(keys) != sorted(parts):
        raise ValueError(f"template placeholders {keys} do not match the parts {sorted(parts)}")
    return PLACEHOLDER_RE.sub(lambda match: parts[match["key"]], template)


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")
