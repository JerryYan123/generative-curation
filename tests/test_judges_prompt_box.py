# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from generative_curation.judges.prompt_box import prompt_box, read_signature

SIGNATURE_SOURCE = '''import dspy
import pydantic
from typing import Literal


class Finding(pydantic.BaseModel):
    """Not part of the box."""
    span: str
    severity: Literal["minor", "major"]


class CheckThing(dspy.Signature):
    """Given a page, list what is wrong.

Rules:
    - be strict
    """
    page: str = dspy.InputField()
    spans: list[str] = dspy.InputField(desc="Candidate spans, "
                                            "one per finding")
    findings: list[Finding] = dspy.OutputField()
'''

EXPECTED_BOX = """Given a page, list what is wrong.

Rules:
    - be strict


Inputs:
- page (str)
- spans (list[str]): Candidate spans, one per finding

Output:
- findings: list of {span: str, severity: Literal["minor", "major"]}"""


def test_box_is_the_cleaned_instructions_then_fields_with_model_lists_expanded(tmp_path):
    source = tmp_path / "judge.py"
    source.write_text(SIGNATURE_SOURCE)
    assert prompt_box(read_signature(source, "CheckThing")) == EXPECTED_BOX


def test_reading_a_signature_imports_nothing_from_dspy(tmp_path):
    source = tmp_path / "judge.py"
    source.write_text(SIGNATURE_SOURCE)
    read_signature(source, "CheckThing")
    assert "dspy" not in sys.modules
