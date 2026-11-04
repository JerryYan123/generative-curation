# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The text of a judge's prompt box, read from its DSPy signature without importing DSPy.

A box is the signature's instructions, exactly as DSPy's chat adapter sends them (the docstring through
``inspect.cleandoc`` and ``textwrap.dedent``, line by line), followed by its fields:
each input as ``- name (type)``, with ``: description`` when the field has one, and the output as
``- name: list of {field: type, ...}`` when it is a list of a pydantic model defined in the same file. Types are
the annotation's source text, so quotes and spacing stay as written. The vendored judges import dspy, pydantic and
dotenv at module level, so the source is parsed, never imported.
"""

import ast
import inspect
import textwrap
from dataclasses import dataclass
from pathlib import Path

INPUT_FIELD = "InputField"
OUTPUT_FIELD = "OutputField"
VENDORED = Path(__file__).parent / "vendored"


@dataclass(frozen=True)
class SignatureField:
    name: str
    annotation: str  # the annotation's source text
    description: str | None


@dataclass(frozen=True)
class Signature:
    instructions: str
    inputs: tuple[SignatureField, ...]
    outputs: tuple[SignatureField, ...]


def read_signature(path: Path, name: str) -> Signature:
    """The instructions and fields of the signature class ``name`` in the source file ``path``."""
    source = path.read_text(encoding="utf-8")
    classes = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
    node = classes[name]
    fields = {INPUT_FIELD: [], OUTPUT_FIELD: []}
    for statement in node.body:
        if not isinstance(statement, ast.AnnAssign) or not isinstance(statement.value, ast.Call):
            continue
        kind = statement.value.func.attr
        description = next((ast.literal_eval(k.value) for k in statement.value.keywords if k.arg == "desc"), None)
        annotation = ast.get_source_segment(source, statement.annotation)
        if kind == OUTPUT_FIELD:
            annotation = _expand_model_list(annotation, statement.annotation, classes, source)
        fields[kind].append(SignatureField(statement.target.id, annotation, description))
    return Signature(
        instructions="\n".join(textwrap.dedent(inspect.cleandoc(ast.get_docstring(node, clean=False))).splitlines()),
        inputs=tuple(fields[INPUT_FIELD]),
        outputs=tuple(fields[OUTPUT_FIELD]),
    )


def prompt_box(signature: Signature) -> str:
    """The box body: instructions, two blank lines, the inputs, a blank line, the output."""
    inputs = [
        f"- {f.name} ({f.annotation})" + (f": {f.description}" if f.description else "") for f in signature.inputs
    ]
    outputs = [f"- {f.name}: {f.annotation}" for f in signature.outputs]
    return "\n".join([signature.instructions, "", "", "Inputs:", *inputs, "", "Output:", *outputs])


def _expand_model_list(text: str, annotation: ast.expr, classes: dict[str, ast.ClassDef], source: str) -> str:
    """``list[Model]`` for a model class in the same file prints as ``list of {field: type, ...}``."""
    is_model_list = (
        isinstance(annotation, ast.Subscript)
        and isinstance(annotation.value, ast.Name)
        and annotation.value.id == "list"
        and isinstance(annotation.slice, ast.Name)
        and annotation.slice.id in classes
    )
    if not is_model_list:
        return text
    model = classes[annotation.slice.id]
    members = [
        f"{s.target.id}: {ast.get_source_segment(source, s.annotation)}"
        for s in model.body
        if isinstance(s, ast.AnnAssign)
    ]
    return "list of {" + ", ".join(members) + "}"
