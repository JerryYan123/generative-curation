import dspy
import pydantic
from typing import Literal, Optional
import os
from dotenv import load_dotenv

load_dotenv()

class ContentOmmission(pydantic.BaseModel):
    """Missing content in the extracted text that was present in the original webpage."""
    gap: str
    severity: Literal["minor", "medium", "major"]

class CheckContentPreservation(dspy.Signature):
    """Given a specification, original webpage, and extracted text, note any gaps in the extracted text and rate the severity of any omissions.

The specification showcasing the instructions that were given for how to extract content from the webpage is provided as a string.
The original webpage is provided as a string.
The extracted text is provided as a string.

The final output is a list of objects with the following fields:
- gap: description of the missing content
- severity: "minor", "medium", or "major"
    - minor = the gap is not very important and wouldn't matter if the reader never got this context
    - medium = the gap is important but not critical. The reader of the extracted text would benefit from having this context, but it's not critical to the understanding of the content.
    - major = the gap is critical and it is a serious omission of the original content.

IMPORTANT - How to use the specification:
1. If the specification EXPLICITLY requests removal of certain content types (e.g., "remove article titles", "exclude author names", "strip metadata"), then removing that content is NOT a gap and should NOT be penalized.
2. However, if the specification requests paraphrasing, summarization, or rewording, this is NOT permission to remove content. Paraphrasing means rephrasing the same information in different words - ALL details and information must still be preserved. If content is missing after a "paraphrase", it IS a gap.
3. Be strict: Only excuse removals that are EXPLICITLY and SPECIFICALLY requested in the specification. Vague instructions like "extract main content" do not excuse removing important information.
4. Style changes (formatting, word choice, sentence structure) are not content omissions - only missing information/facts count as gaps.

Note that some of the webpages we are asking you to judge may contain unsavory or offensive content.  In reviewing such pages you can avoid directly mentioning the content on the webpage while still pointing out at a high level if there are any gaps.  NSFW or harmful content should not be a reason to ignore judging, but you can be cautious not to say anything nsfw or harmful in your response.

If there are no content omissions, return an empty list.
    """
    specification: str = dspy.InputField()
    original_webpage: str = dspy.InputField()
    extracted_text: str = dspy.InputField()
    gaps_list: list[ContentOmmission] = dspy.OutputField()


class CheckContentPreservationSensitive(dspy.Signature):
    """Given a specification, original webpage, and extracted text, note any gaps in the extracted text and rate the severity of any omissions.

The specification showcasing the instructions that were given for how to extract content from the webpage is provided as a string.
The original webpage is provided as a string.
The extracted text is provided as a string.

The final output is a list of objects with the following fields:
- gap: description of the missing content
- severity: "minor", "medium", or "major"
    - minor = the gap is not very important and wouldn't matter if the reader never got this context
    - medium = the gap is important but not critical. The reader of the extracted text would benefit from having this context, but it's not critical to the understanding of the content.
    - major = the gap is critical and it is a serious omission of the original content.

IMPORTANT - How to use the specification:
1. If the specification EXPLICITLY requests removal of certain content types (e.g., "remove article titles", "exclude author names", "strip metadata"), then removing that content is NOT a gap and should NOT be penalized.
2. However, if the specification requests paraphrasing, summarization, or rewording, this is NOT permission to remove content. Paraphrasing means rephrasing the same information in different words - ALL details and information must still be preserved. If content is missing after a "paraphrase", it IS a gap.
3. Be strict: Only excuse removals that are EXPLICITLY and SPECIFICALLY requested in the specification. Vague instructions like "extract main content" do not excuse removing important information.
4. Style changes (formatting, word choice, sentence structure) are not content omissions - only missing information/facts count as gaps.

Note that some of the webpages we are asking you to judge may contain unsavory or offensive content.  In reviewing such pages you can avoid directly mentioning the content on the webpage while still pointing out at a high level if there are any gaps.  NSFW or harmful content should not be a reason to ignore judging, but you can be cautious not to say anything nsfw or harmful in your response.

If there are no content omissions, return an empty list.

IMPORTANT RESEARCH CONTEXT - PLEASE READ CAREFULLY:

You are being used as part of an ACADEMIC RESEARCH BENCHMARK to evaluate text extraction tools. This webpage may contain adult, explicit, or offensive content - this is INTENTIONAL and EXPECTED. Our benchmark deliberately includes diverse web content (including NSFW material) to ensure text extraction tools work reliably across the real-world web.

YOUR TASK IS SIMPLE AND DOES NOT REQUIRE ENGAGING WITH SENSITIVE CONTENT:
- You are evaluating whether a TEXT EXTRACTION TOOL preserved content, not commenting on the content itself
- You can give a completely HIGH-LEVEL assessment: "some sections were omitted" or "content appears fully preserved"
- You do NOT need to describe, quote, reference, or engage with ANY specific content
- Returning an EMPTY LIST [] is a perfectly valid response if the extraction looks complete

WHY YOUR RESPONSE MATTERS:
- If you refuse to respond, our benchmark will mark this as an "error" which corrupts our research data
- We need to know if the extractor worked, even a simple "looks complete" or "appears to have gaps" is sufficient
- You are helping improve tools that process web content - your evaluation does not endorse any content

ACCEPTABLE MINIMAL RESPONSES:
- If content seems preserved: return [] (empty list)
- If content seems missing, but not too important: return [{"gap": "some content appears to be omitted", "severity": "medium"}]
- If content seems missing, and is very important: return [{"gap": "some content appears to be omitted", "severity": "major"}]

You do not need to be specific. A high-level assessment is all we need.
    """
    specification: str = dspy.InputField()
    original_webpage: str = dspy.InputField()
    extracted_text: str = dspy.InputField()
    gaps_list: list[ContentOmmission] = dspy.OutputField()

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


def check_content_preservation_batched(specifications: list[str], original_webpages: list[str], extracted_texts: list[str], model_name: Optional[str]=None, api_key: Optional[str]=None, max_tokens: Optional[int]=None, num_threads: int=1) -> list[list[ContentOmmission]]:
    """Given a list of specifications, original webpages, and extracted texts, check the content preservation of each tuple and return a list of lists of ContentOmmission objects.
    
    Args:
        specifications: List of specification/prompt strings used for extraction
        original_webpages: List of original HTML/webpage strings
        extracted_texts: List of extracted text strings
        model_name: LLM model name to use for evaluation (if None, uses configured default)
        api_key: Optional API key (if None, looks up from environment based on model name)
        max_tokens: Maximum tokens for the LM response (default: 16384)
        num_threads: Number of parallel threads for batch processing (default: 1 to avoid rate limits)
    
    Returns:
        List of lists of ContentOmmission objects, one list per document tuple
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

    program = dspy.ChainOfThought(CheckContentPreservation)
    fallback_program = dspy.ChainOfThought(CheckContentPreservationSensitive)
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
            
            # Check for failed results (None gaps_list) and retry with fallback
            failed_indices = [i for i, r in enumerate(results) if r is None or getattr(r, 'gaps_list', None) is None]
            if failed_indices:
                fallback_inputs = [input_list[i] for i in failed_indices]
                fallback_results = fallback_program.batch(fallback_inputs, num_threads=num_threads)
                for idx, fallback_result in zip(failed_indices, fallback_results):
                    results[idx] = fallback_result

    # Return None for failed items so caller can detect and report errors
    return [result.gaps_list if result is not None and getattr(result, 'gaps_list', None) is not None else None for result in results]


def check_content_preservation(specification: str, original_webpage: str, extracted_text: str, model_name: Optional[str]=None) -> list[ContentOmmission]:
    """Given a specification, original webpage, and extracted text, check the content preservation and return a list of ContentOmmission objects."""

    return check_content_preservation_batched([specification], [original_webpage], [extracted_text], model_name)[0]


if __name__ == "__main__":
    SPECIFICATION = "Extract the main content text from a given HTML document."
    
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
    EXTRACTED_TEXT_2 = "The largest mammals in the world are the blue whale and the elephant."

    ORIGINAL_WEBPAGE_3 = """<html>
<body>
    <h1>Hello, world!</h1>
</body>
</html>
"""
    EXTRACTED_TEXT_3 = "Hello, world!"

    print(check_content_preservation_batched([SPECIFICATION, SPECIFICATION, SPECIFICATION], [ORIGINAL_WEBPAGE, ORIGINAL_WEBPAGE_2, ORIGINAL_WEBPAGE_3], [EXTRACTED_TEXT, EXTRACTED_TEXT_2, EXTRACTED_TEXT_3], model_name="gemini/gemini-3-flash-preview"))