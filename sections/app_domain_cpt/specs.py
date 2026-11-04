# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The three domain specs of the continued-pretraining study (code, math, medical), as release text.

The paper does not print them. Each is a string constant of an as-run experiment file (vendored byte for byte
in ``vendored/``), read with ``ast`` because those files import the training stack. ``specs/`` ships the same
texts for reading; the registry pins their md5s.
"""

import ast
from pathlib import Path

HERE = Path(__file__).parent
VENDORED = HERE / "vendored"
SHIPPED = HERE / "specs"
# Output file -> (vendored source, constant): the spec each domain's GC-LLM corpus was extracted with.
DOMAIN_SPECS = {
    "code.txt": ("code_extraction_sft_v3_base.py", "EXTRACTION_PROMPT"),
    "math.txt": ("mathhelpforum_extraction_sft_v2.py", "MATH_EXTRACTION_PROMPT_V2"),
    "medical.txt": ("medical_extraction_sft_v2.py", "MEDICAL_EXTRACTION_PROMPT_V2"),
}


def domain_specs(out_dir: Path) -> None:
    """Write each domain's spec, verbatim from its source constant."""
    for name, (source, constant) in DOMAIN_SPECS.items():
        (out_dir / name).write_text(spec_text(VENDORED / source, constant), encoding="utf-8", newline="\n")


def spec_text(path: Path, constant: str) -> str:
    """The value of the module-level string ``constant`` in the source file ``path``."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == constant for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{path.name} assigns no {constant}")
