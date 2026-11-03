# Design Doc: Web Extraction Spec Benchmark

**Status:** Ready for Implementation
**Artifacts:** 4x JSONL Spec Registries

## 1. Overview

This system provides a benchmark for evaluating LLM performance on **complex web extraction and transformation tasks**. Unlike generic instruction-following benchmarks, this dataset focuses on realistic ETL (Extract, Transform, Load) and RAG (Retrieval-Augmented Generation) scenarios.

The benchmark consists of **40+ unique specifications** ("specs") divided into four functional groups. By sampling and combining these specs, we can generate thousands of unique, conflicting, and realistic prompt permutations to stress-test model capabilities.

## 2. Data Source Architecture

The specs are stored in four distinct JSONL files, representing different layers of the extraction pipeline.

| File | Role | Description |
| :--- | :--- | :--- |
| **specs_filter.jsonl** | The Gatekeeper | Boolean logic to Keep or Discard a document based on topic/quality. |
| **specs_transform.jsonl** | The Architect | Fundamentally restructures the output (e.g., Prose to Dialogue). |
| **specs_cleaning.jsonl** | The Eraser | Removes specific noise (comments, navigation, legalese). |
| **specs_syntax.jsonl** | The Painter | Enforces strict Markdown syntax and formatting rules. |

### Schema Definition

Each line in the JSONL files adheres to the following JSON schema:

    {
      "key": "bold_ast",
      "group": "syntax",
      "conflicts": ["bold_underscore"],
      "verification": "RULE",
      "spec_type": "FORMAT",
      "instruction": "Use double asterisks `**text**`...",
      "judge_guidelines": null 
    }

* **key**: Unique identifier.
* **group**: The file/functional group it belongs to.
* **conflicts**: A list of keys that are mutually exclusive with this spec.
* **verification**: `RULE` (Deterministic/Regex) or `LLM` (Requires Judge Model).
* **spec_type**: `FORMAT` (Modification) or `FILTER` (Rejection).
* **judge_guidelines**: Null for RULE specs; detailed criteria (Pass/Soft Fail/Hard Fail) for LLM specs.

## 3. Sampling Algorithm (The "Recipe")

To generate a balanced test prompt, the sampler must select specs from the four groups using a specific distribution. **Do not sample uniformly across all files.**

### Recommended Weights per Prompt

1.  **Filter Layer (specs_filter.jsonl):** Sample **0 or 1**.
    * *Reasoning:* These are high-level topic constraints. Sampling multiple (e.g., "Math Focus" AND "History Focus") will result in 0% recall.

2.  **Transformation Layer (specs_transform.jsonl):** Sample **0 or 1**.
    * *Reasoning:* These dictate the shape of the text. You cannot simultaneously ask for a "Dialogue Script" and a "Strict Table Dump".

3.  **Cleaning Layer (specs_cleaning.jsonl):** Sample **2 to 4**.
    * *Reasoning:* These are additive. It is realistic to ask for PII redaction, Footer removal, and Social widget stripping in the same request.

4.  **Syntax Layer (specs_syntax.jsonl):** Sample **2 to 4**.
    * *Reasoning:* These control the "look and feel" and add syntactic complexity.

### Conflict Resolution Logic

The sampler must maintain a `blacklist` during generation to prevent logical contradictions.

**Pseudocode Logic:**

    selected_specs = []
    blacklist = set()

    def attempt_add(spec):
        if spec.key in blacklist:
            return False # Skip this spec
        
        selected_specs.append(spec)
        blacklist.update(spec.conflicts) # Add strict conflicts
        blacklist.add(spec.key)          # Don't add same spec twice
        return True

**Key Conflicts to Watch:**

* **Emphasis:** `bold_ast` vs. `bold_underscore`.
* **Links:** `link_markdown` (keep link) vs. `link_text_only` (strip link) vs. `no_link_flattening`.
* **Content:** `code_extraction_only` is highly destructive and conflicts with almost everything else (summaries, dialogue, simplification).

## 4. Evaluation Methodology

Validation is split into two pipelines based on the `verification` field.

### A. Rule-Based Specs (`verification: RULE`)
These are deterministic. You should implement Python unit tests (Regex/String parsing) to verify them.

* *Example:* `header_normalization`
* *Check:* Parse the Markdown tree. If any `<h1>` tags exist, or if headers skip levels (`#` to `###`), FAIL.

### B. LLM-Based Specs (`verification: LLM`)
These require a Judge LLM (e.g., GPT-4o, Gemini 1.5 Pro). The prompt for the judge must include the **exact** text from the `judge_guidelines` field found in the JSONL.

The Judge should return one of three statuses:

1.  **PASS**: Perfect adherence.
2.  **SOFT_FAIL**: The intent was met, but minor artifacts remain (e.g., a "Subscribe" button text remained despite `cta_removal`).
3.  **HARD_FAIL**: The instruction was ignored (e.g., User comments are still present despite `comment_section_strip`).

## 5. Critical Implementation Notes

### Handling "Filter" Outputs
If a **Filter** spec is active (e.g., `filter_marketing`), the model is instructed to output a specific token: `[DOCUMENT_FILTERED]`.

* **Pipeline Logic:** If the model outputs this token, the evaluation for all other formatting specs should be skipped. The test passes solely if the filter was correctly applied.

### The "Code Extraction" Edge Case
The spec `code_extraction_only` is unique.
* It asks the model to discard all prose.
* If this is sampled, ensure you do **not** sample specs that require prose manipulation (like `eli5_simplification` or `conversational_synthesis`), as there will be no text left to simplify or converse about.
* *Note:* This conflict is handled in the JSONL `conflicts` list, but be aware of it during debugging.

### Markdown vs. HTML
All specs assume the output target is **Markdown**.
* Specs like `pure_markdown` and `image_strip` are designed to force the model away from its training tendency to output HTML/Divs.
* The system should treat the output as a `.md` file for evaluation purposes.