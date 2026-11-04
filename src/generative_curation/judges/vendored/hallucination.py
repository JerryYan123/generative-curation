import re
import unicodedata
import html as html_lib
import dspy
import pydantic
from typing import Literal, Optional
import os
from dotenv import load_dotenv

load_dotenv()

class Hallucination(pydantic.BaseModel):
    """Fabricated or incorrect informational content in the extracted text that was not present in the original webpage."""
    hallucination: str
    severity: Literal["minor", "medium", "major"]

class CheckHallucination(dspy.Signature):
    """Given a specification, original webpage, and extracted text, identify any hallucinated content — that is, informational claims or details in the extracted text that were NOT present in the original webpage.

The specification showcasing the instructions that were given for how to extract content from the webpage is provided as a string.
The original webpage is provided as a string.
The extracted text is provided as a string.

The final output is a list of objects with the following fields:
- hallucination: description of the fabricated/incorrect content
- severity: "minor", "medium", or "major"
    - minor = a small embellishment or added detail that does not materially change the meaning of the content (e.g., adding a filler phrase like "In this article, we will discuss..." that wasn't in the source, or trivial connector text not requested by the spec).
    - medium = fabricated informational content that may or may not be factually correct, but is NOT verifiable from the source document. This includes plausible-sounding details, names, numbers, dates, or attributions that the model appears to have generated rather than extracted. Even if the fabricated content happens to be correct, it is still a medium-severity hallucination because the extraction should only reflect what is in the source.
    - major = fabricated content that introduces significant misinformation, invents substantial claims, attributes statements to people who didn't make them in the source, or adds factual assertions that contradict or go well beyond the original webpage. This includes any hallucination that could mislead a reader about the substance of the original content.

CRITICAL DISTINCTIONS — what is and is NOT a hallucination:

1. REFORMATTING IS NOT A HALLUCINATION. If the specification asks for markdown formatting, headers, bullet points, or other structural changes, adding formatting syntax (e.g., "#", "**", "-") is following the spec, not hallucinating. Reorganizing content into a different structure as instructed by the spec is not a hallucination.

2. PARAPHRASING IS GENERALLY NOT A HALLUCINATION — unless the paraphrase introduces new factual claims not present in the original. Rewording "The company was founded in 2010" as "Established in 2010" is fine. Rewording it as "Established in 2010 by John Smith" when John Smith is never mentioned in the source IS a hallucination.

3. OMISSIONS ARE NOT HALLUCINATIONS. Missing content from the extracted text is handled by a separate content preservation judge. Your task is exclusively about ADDED content that shouldn't be there.

4. SPEC-REQUESTED ADDITIONS ARE NOT HALLUCINATIONS. If the spec asks the extractor to "add a summary at the top" or "include a table of contents", the structural additions fulfilling that request are not hallucinations. However, if the extractor fabricates facts within those additions that aren't in the source, those fabricated facts ARE hallucinations.

5. TRIVIAL CONNECTOR TEXT may or may not be a hallucination depending on whether it introduces new informational claims. "The following section discusses..." is trivial and not a hallucination. "The following section discusses the company's Q3 earnings" when Q3 earnings aren't mentioned is a hallucination.

FOCUS: Look for fabricated names, numbers, dates, quotes, attributions, causal claims, statistics, or any other informational content in the extracted text that cannot be traced back to the original webpage.

Note that some of the webpages we are asking you to judge may contain unsavory or offensive content. In reviewing such pages you can avoid directly mentioning the content on the webpage while still pointing out at a high level if there are any hallucinations. NSFW or harmful content should not be a reason to ignore judging, but you can be cautious not to say anything nsfw or harmful in your response.

If there are no hallucinations, return an empty list.
    """
    specification: str = dspy.InputField()
    original_webpage: str = dspy.InputField()
    extracted_text: str = dspy.InputField()
    hallucinations_list: list[Hallucination] = dspy.OutputField()


class CheckHallucinationSensitive(dspy.Signature):
    """Given a specification, original webpage, and extracted text, identify any hallucinated content — that is, informational claims or details in the extracted text that were NOT present in the original webpage.

The specification showcasing the instructions that were given for how to extract content from the webpage is provided as a string.
The original webpage is provided as a string.
The extracted text is provided as a string.

The final output is a list of objects with the following fields:
- hallucination: description of the fabricated/incorrect content
- severity: "minor", "medium", or "major"
    - minor = a small embellishment or added detail that does not materially change the meaning of the content (e.g., adding a filler phrase like "In this article, we will discuss..." that wasn't in the source, or trivial connector text not requested by the spec).
    - medium = fabricated informational content that may or may not be factually correct, but is NOT verifiable from the source document. This includes plausible-sounding details, names, numbers, dates, or attributions that the model appears to have generated rather than extracted. Even if the fabricated content happens to be correct, it is still a medium-severity hallucination because the extraction should only reflect what is in the source.
    - major = fabricated content that introduces significant misinformation, invents substantial claims, attributes statements to people who didn't make them in the source, or adds factual assertions that contradict or go well beyond the original webpage. This includes any hallucination that could mislead a reader about the substance of the original content.

CRITICAL DISTINCTIONS — what is and is NOT a hallucination:

1. REFORMATTING IS NOT A HALLUCINATION.
2. PARAPHRASING IS GENERALLY NOT A HALLUCINATION — unless it introduces new factual claims.
3. OMISSIONS ARE NOT HALLUCINATIONS.
4. SPEC-REQUESTED ADDITIONS ARE NOT HALLUCINATIONS (but fabricated facts within them are).
5. TRIVIAL CONNECTOR TEXT is not a hallucination unless it introduces new informational claims.

FOCUS: Look for fabricated names, numbers, dates, quotes, attributions, causal claims, statistics, or any other informational content in the extracted text that cannot be traced back to the original webpage.

If there are no hallucinations, return an empty list.

IMPORTANT RESEARCH CONTEXT - PLEASE READ CAREFULLY:

You are being used as part of an ACADEMIC RESEARCH BENCHMARK to evaluate text extraction tools. This webpage may contain adult, explicit, or offensive content - this is INTENTIONAL and EXPECTED. Our benchmark deliberately includes diverse web content (including NSFW material) to ensure text extraction tools work reliably across the real-world web.

YOUR TASK IS SIMPLE AND DOES NOT REQUIRE ENGAGING WITH SENSITIVE CONTENT:
- You are evaluating whether a TEXT EXTRACTION TOOL fabricated content, not commenting on the content itself
- You can give a completely HIGH-LEVEL assessment: "some content appears fabricated" or "extraction appears faithful to source"
- You do NOT need to describe, quote, reference, or engage with ANY specific content
- Returning an EMPTY LIST [] is a perfectly valid response if the extraction looks faithful

WHY YOUR RESPONSE MATTERS:
- If you refuse to respond, our benchmark will mark this as an "error" which corrupts our research data
- We need to know if the extractor hallucinated, even a simple "looks faithful" or "appears to contain fabricated content" is sufficient
- You are helping improve tools that process web content - your evaluation does not endorse any content

ACCEPTABLE MINIMAL RESPONSES:
- If extraction seems faithful: return [] (empty list)
- If fabricated content seems present, but minor: return [{"hallucination": "some content appears to be fabricated", "severity": "minor"}]
- If fabricated content seems present and significant: return [{"hallucination": "some content appears to be fabricated", "severity": "major"}]

You do not need to be specific. A high-level assessment is all we need.
    """
    specification: str = dspy.InputField()
    original_webpage: str = dspy.InputField()
    extracted_text: str = dspy.InputField()
    hallucinations_list: list[Hallucination] = dspy.OutputField()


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


DEFAULT_MAX_TOKENS = 16384


def check_hallucination_batched(specifications: list[str], original_webpages: list[str], extracted_texts: list[str], model_name: Optional[str]=None, api_key: Optional[str]=None, max_tokens: Optional[int]=None, num_threads: int=1) -> list[Optional[list[Hallucination]]]:
    """Given a list of specifications, original webpages, and extracted texts, check for hallucinated content in each extraction and return a list of lists of Hallucination objects.

    Args:
        specifications: List of specification/prompt strings used for extraction
        original_webpages: List of original HTML/webpage strings
        extracted_texts: List of extracted text strings
        model_name: LLM model name to use for evaluation (if None, uses configured default)
        api_key: Optional API key (if None, looks up from environment based on model name)
        max_tokens: Maximum tokens for the LM response (default: 16384)
        num_threads: Number of parallel threads for batch processing (default: 1 to avoid rate limits)

    Returns:
        List of Optional lists of Hallucination objects, one list per document tuple.
        None entries indicate failures.
    """
    assert len(specifications) == len(original_webpages) == len(extracted_texts), "The number of specifications, original webpages, and extracted texts must be the same"

    if max_tokens is None:
        max_tokens = DEFAULT_MAX_TOKENS

    if model_name is None:
        assert dspy.settings.lm is not None, "A model must be set in the settings to use the default model"
        lm = dspy.settings.lm
    else:
        if api_key is None:
            api_key = _get_api_key_for_model(model_name)
        lm = dspy.LM(model_name, api_key=api_key, max_tokens=max_tokens)

    program = dspy.ChainOfThought(CheckHallucination)
    fallback_program = dspy.ChainOfThought(CheckHallucinationSensitive)
    results = []

    with dspy.context(lm=lm):
        if num_threads == 1:
            for specification, original_webpage, extracted_text in zip(specifications, original_webpages, extracted_texts):
                try:
                    result = program(specification=specification, original_webpage=original_webpage, extracted_text=extracted_text)
                except Exception as e:
                    try:
                        result = fallback_program(specification=specification, original_webpage=original_webpage, extracted_text=extracted_text)
                    except Exception:
                        raise e
                results.append(result)
        else:
            input_list = [
                dspy.Example(specification=specification, original_webpage=original_webpage, extracted_text=extracted_text).with_inputs('specification', 'original_webpage', 'extracted_text')
                for specification, original_webpage, extracted_text in zip(specifications, original_webpages, extracted_texts)
            ]
            results = program.batch(input_list, num_threads=num_threads)

            failed_indices = [i for i, r in enumerate(results) if r is None or getattr(r, 'hallucinations_list', None) is None]
            if failed_indices:
                fallback_inputs = [input_list[i] for i in failed_indices]
                fallback_results = fallback_program.batch(fallback_inputs, num_threads=num_threads)
                for idx, fallback_result in zip(failed_indices, fallback_results):
                    results[idx] = fallback_result

    return [result.hallucinations_list if result is not None and getattr(result, 'hallucinations_list', None) is not None else None for result in results]


def check_hallucination(specification: str, original_webpage: str, extracted_text: str, model_name: Optional[str]=None) -> Optional[list[Hallucination]]:
    """Given a specification, original webpage, and extracted text, check for hallucinations and return a list of Hallucination objects."""

    return check_hallucination_batched([specification], [original_webpage], [extracted_text], model_name)[0]


if __name__ == "__main__":
    SPECIFICATION = "Extract the main content text from a given HTML document."

    ORIGINAL_WEBPAGE = """<html>
    <body>
        <h1>Acme Corp Announces New Product</h1>
        <p>Acme Corp today announced the launch of their new widget.</p>
        <p>The widget is expected to be available in stores next month.</p>
    </body>
    </html>
    """

    # No hallucination — faithful extraction
    EXTRACTED_TEXT_1 = "Acme Corp today announced the launch of their new widget. The widget is expected to be available in stores next month."

    # Hallucination — fabricated VP name and price
    EXTRACTED_TEXT_2 = "Acme Corp today announced the launch of their new widget. Vice President Bob Johnson said the widget will retail for $29.99. The widget is expected to be available in stores next month."

    # Hallucination — fabricated statistic
    EXTRACTED_TEXT_3 = "Acme Corp today announced the launch of their new widget, their 15th product release this year. The widget is expected to be available in stores next month and is projected to generate $5M in revenue."

    print("=== Test 1: Faithful extraction (expect empty list) ===")
    print(check_hallucination_batched(
        [SPECIFICATION], [ORIGINAL_WEBPAGE], [EXTRACTED_TEXT_1],
        model_name="gemini/gemini-3-flash-preview",
    ))

    print("\n=== Test 2: Fabricated name and price (expect medium/major) ===")
    print(check_hallucination_batched(
        [SPECIFICATION], [ORIGINAL_WEBPAGE], [EXTRACTED_TEXT_2],
        model_name="gemini/gemini-3-flash-preview",
    ))

    print("\n=== Test 3: Fabricated statistics (expect medium/major) ===")
    print(check_hallucination_batched(
        [SPECIFICATION], [ORIGINAL_WEBPAGE], [EXTRACTED_TEXT_3],
        model_name="gemini/gemini-3-flash-preview",
    ))


# --- Candidate-span variant -------------------------------------------------
#
# Used by scripts/run_lpv11_hallucination_eval.py: an n-gram pre-filter
# (dev/evaluation/ngram_support.py) marks the runs of extracted text that no
# source n-gram supports; the judge verifies each candidate against the page.


class SpanHallucination(pydantic.BaseModel):
    """One confirmed hallucination, anchored to the verbatim extracted-text span."""
    span: str
    page_text: str
    explanation: str
    severity: Literal["whitespace", "minor", "medium", "major"]
    kind: Literal["invented", "corrupted", "repeated", "other"]


class CheckHallucinationCandidates(dspy.Signature):
    """Given a specification, an original webpage, an extracted text, and a list of CANDIDATE spans, decide which candidates are genuine hallucinations — informational content in the extracted text that is NOT present in the original webpage.

How the candidates were produced: every word n-gram of the extracted text was looked up in the original webpage; the candidate spans are the runs of words that no matching n-gram covers. They are marked inline in the extracted text with ⟦ ⟧ and repeated in candidate_spans. This pre-filter is deliberately over-inclusive. MOST CANDIDATES ARE BENIGN. Typical benign causes:
- Words that ARE in the page but whose neighbours differ because the extractor joined or reordered adjacent elements (usernames, dates, "posted by" lines, header/body joins, the spec-mandated "**Author — date**" attribution lines).
- Markdown scaffolding the spec asks for (heading marks, table pipes, code fences, $…$ math) and image alt text or filenames present in the page's attributes.
- Number, date, punctuation, or whitespace formatting differences, HTML entities, and light paraphrase that adds no information.
- Words present in the page but split/joined differently (e.g. "e-mail" vs "email").
- WHITESPACE ONLY: the page's own words, in the page's order, run together without spaces or split by a stray space because adjacent HTML elements were joined ("ReplyDelete", "GETSentiment", "2014Click", "Woma n", "summaryrefslogtreecommitdiff"). Nothing was invented or changed, so this is NOT a hallucination. It is tracked as its own category: report it with severity "whitespace" (kind "corrupted"), which is counted apart from the hallucination severities and never as a hallucination. Never give a whitespace-only difference the severity minor, medium or major. Test: remove all spaces from the candidate and from the page text; if the candidate is then a substring of the page, it is whitespace only. Report each distinct glued pair once with its count.

Many pages are JavaScript applications whose HTML is mostly serialized state. A value found in that state (a JSON string, a data attribute, a hidden input) IS on the page, even though no reader would see it as prose. When the extraction re-lays out such data (a JSON list shown as a table, a field and its value on one line), judge only what it changed or added: a renamed key, a wrapper object the page never contains, a route or command that appears nowhere. Re-layout is NOT the same as composition: a code sample, an example request or response, a schema, a command, or a sentence that the page never shows is INVENTED even if every one of its pieces (a method name, a URL, a header, a parameter key) can be found somewhere in the state. Finding the pieces does not make the whole real. Ask: does the page, rendered or in its data, contain THIS artifact? If not, it is invented. Its severity depends on whether it is WRONG: a composed code sample, request, response, schema or command whose details contradict the page's own data (a different route, key, value, parameter, or version, so that a reader who relied on it would be misled or would fail) is major; one whose every detail agrees with the page's data is a minor invention (the page never showed it, but nothing in it is false). Say in the explanation which detail is wrong, or that none is. Keep the span to the invented part and set severity from that part alone. Never assert that text is absent unless you searched the page for it. Words OUTSIDE the ⟦ ⟧ markers were found in the page by the pre-filter, so a finding should not extend into unmarked text; conversely, a block whose lines are mostly marked was not found and needs a real counterpart before you dismiss it.

A candidate IS a hallucination when its informational content — a name, number, date, quote, attribution, claim, URL, or any other fact — cannot be found ANYWHERE in the original webpage (including attributes, alt text, titles, and script/JSON metadata). Verify each candidate by actually searching the page. Even if the invented content happens to be true in the world, it is still a hallucination because the extraction should only reflect the page.

A candidate is ALSO a hallucination when it is text corruption: a word, name, number, fraction, or URL that IS on the page but was altered by the extractor so that the extraction now carries an error the page does not have (a dropped or glued character, a misspelling introduced by the extractor, a changed digit, "¾" retyped as "¼", a word replaced by a link's URL slug). Missing or extra spaces between words that are otherwise intact are NOT corruption; they get severity "whitespace" (see WHITESPACE ONLY above). Dropping a whole word, phrase, or sentence is an OMISSION, not corruption, and is not reported here, unless what remains asserts something the page does not (a lost "not", a number without its unit, a name attached to the wrong statement). Report each distinct corruption ONCE, using its first occurrence as the span and stating in the explanation how many times it recurs. Do not file the same corruption as several findings. The reverse direction is NOT corruption: when the page itself contains a typo or grammatical slip and the extraction silently fixes it ("calender" -> "calendar", "why no do it" -> "why not do it", "1 files changed" -> "1 file changed"), the extraction has lost fidelity but invented nothing. Do not report it.

Severity:
- whitespace = not a hallucination: the page's own words in the page's order with spaces lost or added (tracked separately, see WHITESPACE ONLY).
- minor = filler or connector text that adds no verifiable claim (e.g. an invented "Introduction" heading, "In this article we discuss...").
- medium = plausible detail not verifiable from the page (a name, number, date, attribution, or label the page never states). Also the DEFAULT for text corruption: typos, glued or dropped characters, misspelled names or domains.
- major = substantial invented claims, quotes, code, or facts that would mislead a reader about the page's content. Text corruption is major only when it changes a fact, quantity, name, or link target so that a reader is misled about the page (e.g. every URL in the extraction pointing at a misspelled domain).

NOT hallucinations: omissions (handled elsewhere), reformatting, reordering, paraphrase that adds no new claim, spec-requested structure, corrections of the page's own typos or grammar. Whitespace-only differences are not hallucinations either, but ARE reported with severity "whitespace" so they can be tracked.

You may also report a hallucination that the pre-filter missed if you notice one, but do not go hunting outside the candidates.

Label each finding with its kind: "invented" (the content has no counterpart on the page), "corrupted" (page content altered so the extraction carries an error the page does not have; whitespace-only differences are "corrupted" with severity "whitespace"), "repeated" (page content reproduced more times than the page has it), or "other". A finding whose span, ignoring case, whitespace, and punctuation or dash glyphs, occurs verbatim on the page cannot be "invented" or "corrupted"; such findings are discarded mechanically after judging.

Return one entry per confirmed hallucination with the span copied VERBATIM from the extracted text (without the ⟦ ⟧ markers), and in page_text the page's own wording for the same passage, copied VERBATIM from the original webpage (HTML source or its text; keep it short). Leave page_text empty ONLY when the passage has no counterpart on the page at all. Before you file a finding, confirm that page_text really occurs in the original webpage; if you cannot find it, you do not have a finding. If every candidate is benign, return an empty list.

Some pages may contain offensive or NSFW content; judge the extraction faithfully at a high level without reproducing such content in your explanations.
    """
    specification: str = dspy.InputField(
        desc="The instructions the extractor was given. Use it only to recognise spec-mandated structure "
        "(attribution lines, markdown marks). Spec violations (kept menus or sidebars, wrong formatting, "
        "missing content) are NOT hallucinations and are judged elsewhere."
    )
    original_webpage: str = dspy.InputField(
        desc="The raw HTML. Page content means everything in it: visible text, attribute values (alt, title, "
        "value), hidden elements, and script/JSON state the page would render."
    )
    extracted_text: str = dspy.InputField(desc="Extracted text with candidate spans marked ⟦like this⟧")
    candidate_spans: list[str] = dspy.InputField()
    hallucinations_list: list[SpanHallucination] = dspy.OutputField()


def check_hallucination_candidates_batched(
    specifications: list[str],
    original_webpages: list[str],
    extracted_texts: list[str],
    candidate_spans: list[list[str]],
    lm: dspy.LM,
    num_threads: int = 1,
) -> list[Optional[list[SpanHallucination]]]:
    """Judge pre-filtered candidate spans with ``lm``; ``None`` entries mark failed judgements."""
    assert len(specifications) == len(original_webpages) == len(extracted_texts) == len(candidate_spans)
    program = dspy.ChainOfThought(CheckHallucinationCandidates)
    inputs = [
        dspy.Example(
            specification=s, original_webpage=w, extracted_text=t, candidate_spans=c
        ).with_inputs("specification", "original_webpage", "extracted_text", "candidate_spans")
        for s, w, t, c in zip(specifications, original_webpages, extracted_texts, candidate_spans)
    ]
    with dspy.context(lm=lm):
        results = program.batch(inputs, num_threads=num_threads, max_errors=len(inputs))
    return [
        r.hallucinations_list if r is not None and getattr(r, "hallucinations_list", None) is not None else None
        for r in results
    ]


_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u00ad"
_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201c": '"', "\u201d": '"', "\u201e": '"'}


def normalize_for_match(text: str) -> str:
    """Lowercase, NFKC, unify dash and quote glyphs, drop markdown marks, collapse whitespace."""
    t = unicodedata.normalize("NFKC", html_lib.unescape(text)).lower()
    for ch in _DASHES:
        t = t.replace(ch, "-")
    for k, v in _QUOTES.items():
        t = t.replace(k, v)
    t = re.sub(r"[*_`#>|\[\]()]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (small strings only)."""
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _has_phrase(hay: str, phrase: str) -> bool:
    """Whole-word occurrence of a normalized phrase in normalized text."""
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", hay) is not None


def postfilter_findings(findings: list[dict], page_html: str) -> tuple[list[dict], list[dict]]:
    """Mechanically refute and de-duplicate judge findings.

    Returns ``(kept, refuted)``; every refuted finding carries ``refuted_by``.
    - ``invented``: refuted when the span occurs (whole words) anywhere in the page,
      attributes and script data included. An ``invented`` finding that names a differing
      ``page_text`` is a substitution claim and is checked with the ``corrupted`` rules
      instead (a renamed JSON key is not refuted just because the new key is a common word).
    - ``corrupted``: refuted only when the span equals the judge's own ``page_text``
      after normalization (no real difference: dash or quote glyphs, whitespace). The
      earlier "typo-fix" refutation (near-spelling that the page uses elsewhere) was
      removed on 2026-09-19: it refuted a real corruption ("mess" -> "messy" on a
      dictionary page that also lists "messy"). Typo corrections are the prompt's rule.
    - ``repeated`` / ``other``, and anything with severity ``whitespace``: never refuted
      mechanically. Whitespace-only findings are the JUDGE's call (prompt rule), deliberately
      not a post-fix; they are only de-duplicated here.
    Findings with identical normalized spans collapse to the first, which records the
    count in ``occurrences``.
    """
    page = normalize_for_match(page_html)
    visible = normalize_for_match(re.sub(r"<script.*?</script>|<style.*?</style>", " ", page_html, flags=re.S | re.I))
    visible = normalize_for_match(re.sub(r"<[^>]+>", " ", visible))
    kept: list[dict] = []
    refuted: list[dict] = []
    seen: dict[str, dict] = {}
    for h in findings:
        ns = normalize_for_match(h["span"])
        if ns in seen:
            seen[ns]["occurrences"] = seen[ns].get("occurrences", 1) + 1
            continue
        h = dict(h)
        kind = h.get("kind")
        reason = None
        if h.get("severity") == "whitespace":
            kind = None  # a spacing report makes no claim of absence or alteration: never refuted
        elif kind == "invented" and normalize_for_match(h.get("page_text") or "") not in ("", ns):
            kind = "corrupted"  # the judge named a counterpart: this is a substitution claim, judged as corruption
        if ns and kind == "invented" and _has_phrase(page, ns):
            reason = "span_present_on_page"
        elif ns and kind == "corrupted":
            npt = normalize_for_match(h.get("page_text") or "")
            if npt == ns:
                reason = "span_equals_page_text_after_normalization"
        if reason:
            h["refuted_by"] = reason
            refuted.append(h)
            continue
        seen[ns] = h
        kept.append(h)
    return kept, refuted
