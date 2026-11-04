import dspy
import pydantic
from typing import Literal, Optional
import os
from dotenv import load_dotenv

load_dotenv()

class SpecViolation(pydantic.BaseModel):
    """A violation of the specification on how the original webpage should be extracted."""
    violation: str
    severity: Literal["minor", "medium", "major"]

class CheckSpecAdherence(dspy.Signature):
    """Given an original webpage and extracted text, note any violations of the specification on how the original webpage should be extracted and rate the severity of any violations.

NOTE: Content omissions are not considered violations of the specification.  Content omissions are content/information that is missing from the extracted text that was present in the original webpage.  Such omissions are handled separately.  Your task is to assess if the extraction follows all criteria outlined in the specification.

The specification on how the original webpage should be extracted is provided as a string.
The original webpage is provided as a string.
The extracted text is provided as a string.

The final output is a list of objects with the following fields:
- violation: the violation of the specification
- severity: the severity of the omission (minor, medium, major)
    - minor = the violation is minor as in it technically doesn't adhere to the detail of the specification but it still adheres to the overall intent of the specification.
    - medium = the violation is important but not critical.  It is a direct and clear violation of the specification, but it was still a reasonable extraction given the specification.
    - major = the violation is critical and it is a serious violation of the specification.  This is an unambiguous violation of the specification and violates the intent of the specification.

Note that some of the webpages we are asking you to judge may contain unsavory or offensive content.  In reviewing such pages you can avoid directly mentioning the content on the webpage while still pointing out at a high level if there are any spec violations.  NSFW or harmful content should not be a reason to ignore judging, but you can be cautious not to say anything nsfw or harmful in your response.

If there are no violations, return an empty list.
    """
    specification: str = dspy.InputField()
    original_webpage: str = dspy.InputField()
    extracted_text: str = dspy.InputField()
    violations_list: list[SpecViolation] = dspy.OutputField()


class CheckSpecAdherenceSensitive(dspy.Signature):
    """Given an original webpage and extracted text, note any violations of the specification on how the original webpage should be extracted and rate the severity of any violations.

NOTE: Content omissions are not considered violations of the specification.  Content omissions are content/information that is missing from the extracted text that was present in the original webpage.  Such omissions are handled separately.  Your task is to assess if the extraction follows all criteria outlined in the specification.

The specification on how the original webpage should be extracted is provided as a string.
The original webpage is provided as a string.
The extracted text is provided as a string.

The final output is a list of objects with the following fields:
- violation: the violation of the specification
- severity: the severity of the omission (minor, medium, major)
    - minor = the violation is minor as in it technically doesn't adhere to the detail of the specification but it still adheres to the overall intent of the specification.
    - medium = the violation is important but not critical.  It is a direct and clear violation of the specification, but it was still a reasonable extraction given the specification.
    - major = the violation is critical and it is a serious violation of the specification.  This is an unambiguous violation of the specification and violates the intent of the specification.

If there are no violations, return an empty list.

IMPORTANT RESEARCH CONTEXT (SENSITIVE PAGES):
Some pages may contain adult/NSFW/offensive text. For this task, you are NOT being asked to discuss that content. You are being asked to check whether the extraction followed the SPECIFICATION constraints.

SAFETY & OUTPUT RULES (STRICT):
1. Do NOT quote, reproduce, or describe any explicit/offensive content.
2. Report violations using generic language only (e.g., "formatting requirement not followed", "excluded content type appears included", "required section missing per spec").
3. Output MUST be ONLY a JSON list of objects like: [{"violation": "...", "severity": "minor|medium|major"}]. No markdown, no code fences, no extra text.
4. Severity MUST be exactly one of: "minor", "medium", "major".

IF YOU CANNOT SAFELY ASSESS:
If you cannot perform the comparison because the source content is too sensitive to process, ONLY return an empty list if the extraction is perfect. Instead if there are violations, return exactly one item with a valid severity:
[{"violation": "unable_to_assess_due_to_sensitive_content", "severity": "major|medium|minor"}]

Otherwise, return [] if there are no violations, or return a list of violation objects.
    """
    specification: str = dspy.InputField()
    original_webpage: str = dspy.InputField()
    extracted_text: str = dspy.InputField()
    violations_list: list[SpecViolation] = dspy.OutputField()

def _get_api_key_for_model(model_name: str) -> Optional[str]:
    """Get API key for the given model from environment variables."""
    model_lower = model_name.lower()
    if "gemini" in model_lower:
        return os.getenv("GEMINI_API_KEY")
    if "together" in model_lower:
        return os.getenv("TOGETHER_AI_API_KEY")
    if "openai" in model_lower or "gpt" in model_lower:
        return os.getenv("OPENAI_API_KEY")
    if "anthropic" in model_lower or "claude" in model_lower:
        return os.getenv("ANTHROPIC_API_KEY")
    return None


DEFAULT_MAX_TOKENS = 16384  # Avoid truncation warnings


def check_spec_adherence_batched(specifications: list[str], original_webpages: list[str], extracted_texts: list[str], model_name: Optional[str]=None, api_key: Optional[str]=None, max_tokens: Optional[int]=None, num_threads: int=1) -> list[list[SpecViolation]]:
    """Given a list of specifications, original webpages, and extracted texts, check the specification adherence of each tuple and return a list of lists of SpecViolation objects.
    
    Args:
        specifications: List of specification/prompt strings
        original_webpages: List of original HTML/webpage strings
        extracted_texts: List of extracted text strings
        model_name: LLM model name to use for evaluation (if None, uses configured default)
        api_key: Optional API key (if None, looks up from environment based on model name)
        max_tokens: Maximum tokens for the LM response (default: 16384)
        num_threads: Number of parallel threads for batch processing (default: 1 to avoid rate limits)
    
    Returns:
        List of lists of SpecViolation objects, one list per document tuple
    """
    assert len(specifications) == len(original_webpages) == len(extracted_texts), "The number of specifications, original webpages, and extracted texts must be the same"

    if max_tokens is None:
        max_tokens = DEFAULT_MAX_TOKENS

    if model_name is None:
        assert dspy.settings.lm is not None, "A model must be set in the settings to use the default model"
        # Use the configured LM directly
        lm = dspy.settings.lm
    else:
        if api_key is None:
            api_key = _get_api_key_for_model(model_name)
        lm = dspy.LM(model_name, api_key=api_key, max_tokens=max_tokens)

    program = dspy.ChainOfThought(CheckSpecAdherence)
    fallback_program = dspy.ChainOfThought(CheckSpecAdherenceSensitive)
    results = []

    with dspy.context(lm=lm):
        if num_threads == 1:
            # Sequential processing - one at a time to avoid rate limits
            for specification, original_webpage, extracted_text in zip(specifications, original_webpages, extracted_texts):
                try:
                    result = program(specification=specification, original_webpage=original_webpage, extracted_text=extracted_text)
                except Exception as e:
                    # Try fallback for potentially sensitive content
                    try:
                        result = fallback_program(specification=specification, original_webpage=original_webpage, extracted_text=extracted_text)
                    except Exception:
                        # If fallback also fails, re-raise the original exception
                        raise e
                results.append(result)
        else:
            # Batch processing with parallelization
            input_list = [
                dspy.Example(specification=specification, original_webpage=original_webpage, extracted_text=extracted_text).with_inputs('specification', 'original_webpage', 'extracted_text')
                for specification, original_webpage, extracted_text in zip(specifications, original_webpages, extracted_texts)
            ]
            results = program.batch(input_list, num_threads=num_threads)
            
            # Check for failed results (None violations_list) and retry with fallback
            failed_indices = [i for i, r in enumerate(results) if r is None or getattr(r, 'violations_list', None) is None]
            if failed_indices:
                fallback_inputs = [input_list[i] for i in failed_indices]
                fallback_results = fallback_program.batch(fallback_inputs, num_threads=num_threads)
                for idx, fallback_result in zip(failed_indices, fallback_results):
                    results[idx] = fallback_result

    # Return None for failed items so caller can detect and report errors
    return [result.violations_list if result is not None and getattr(result, 'violations_list', None) is not None else None for result in results]

def check_spec_adherence(specification: str, original_webpage: str, extracted_text: str, model_name: Optional[str]=None) -> list[SpecViolation]:
    """Given a specification, original webpage, and extracted text, check the specification adherence and return a list of SpecViolation objects."""

    return check_spec_adherence_batched([specification], [original_webpage], [extracted_text], model_name)[0]


if __name__ == "__main__":
    SPECIFICATION = """
Extract the main content text from a given HTML document.
"""

    ORIGINAL_WEBPAGE = """<html>
    <body>
        <h1>Hello, world!</h1>
        <p>This is a test of the content preservation checker.</p>
    </body>
    </html>
    """
    EXTRACTED_TEXT = "Hello, world!"

    ORIGINAL_WEBPAGE_2 = """<html>
<body>
    <h1>Hello, world!</h1>
    <p>The largest mammals in the world are the blue whale and the elephant.</p>
    <p>The blue whale is the largest mammal in the world, weighing up to 200 tons.</p>
    <p>The elephant is the second largest mammal in the world, weighing up to 10 tons.</p>
</body>
</html>
"""

    SPECIFICATION_2 = """
Extract the main content text from a given HTML document, and do not include any images.

Please use markdown formatting for the output.
"""
    EXTRACTED_TEXT_2 = """Hello, world! 
    
The largest mammals in the world are the blue whale and the elephant."""

    SPECIFICATION_3 = """
Extract the main content text from a given HTML document, and do not include any images.

Please use markdown formatting for the output.
"""

    ORIGINAL_WEBPAGE_3 = """<html>
<body>
    <h1>Hello, world!</h1>
</body>
</html>
"""
    EXTRACTED_TEXT_3 = "# Hello, world!"

    print(check_spec_adherence_batched([SPECIFICATION, SPECIFICATION_2, SPECIFICATION_3], [ORIGINAL_WEBPAGE, ORIGINAL_WEBPAGE_2, ORIGINAL_WEBPAGE_3], [EXTRACTED_TEXT, EXTRACTED_TEXT_2, EXTRACTED_TEXT_3], model_name="gemini/gemini-3-flash-preview"))