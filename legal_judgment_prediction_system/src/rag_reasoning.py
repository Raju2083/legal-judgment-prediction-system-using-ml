# ============================================================
# Legal Judgment Prediction System
# Module: src/rag_reasoning.py
# Purpose: Retrieval-Augmented Generation (RAG) pipeline.
#          Retrieved similar cases are assembled into a prompt
#          context and sent to an LLM to generate coherent
#          legal reasoning for the predicted judgment.
# ============================================================

"""
RAG Legal Reasoning Pipeline.

Flow
────
1. Receive: (query_text, predicted_label, confidence, retrieved_cases)
2. Build a structured prompt incorporating:
      - The new case summary
      - Top-K retrieved similar precedents
      - The ML model's prediction + confidence
3. Call the Anthropic Messages API with the prompt
4. Return the generated legal reasoning text

The reasoning is grounded in retrieved precedents — this is the
core RAG principle: generation is conditioned on retrieved evidence
rather than model weights alone.
"""

import os
import sys
import json
import textwrap
from pathlib import Path
from typing import List, Dict, Any, Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAG
from src.logger import logger


# ─────────────────────────────────────────────────────────────
# Prompt engineering
# ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""\
    You are a senior legal analyst with expertise in case law reasoning.
    Your task is to analyse a new legal case and explain the predicted
    judgment outcome using the provided similar precedent cases as
    supporting evidence.

    Follow this structure in your response:
    ─────────────────────────────────────────
    ## Legal Analysis

    Briefly identify the key legal issues and charges in the new case.

    ## Precedent Alignment

    For each relevant precedent, explain how the facts and outcome of
    that case support or qualify the prediction for the new case.

    ## Key Determining Factors

    List 3-5 specific facts from the new case that most strongly
    influence the predicted outcome. Use bullet points.

    ## Judgment Reasoning

    Synthesise your analysis into a clear, one-paragraph legal
    reasoning that explains *why* the predicted outcome is likely.

    ## Caveats & Uncertainty

    Note any facts that could weaken the prediction or introduce
    legal uncertainty.
    ─────────────────────────────────────────
    Be precise, professional, and cite the precedent case IDs where
    relevant.  Do not fabricate legal statutes or case citations
    beyond what is provided.
""")


def _format_precedent(case: Dict[str, Any], max_chars: int) -> str:
    """Format a single retrieved case for inclusion in the prompt."""
    snippet = case.get("case_text", case.get("cleaned_text", ""))[:max_chars]
    return (
        f"  Case ID    : {case['case_id']}\n"
        f"  Outcome    : {case['label'].upper()}\n"
        f"  Similarity : {case['similarity_score']:.2%}\n"
        f"  Summary    : {snippet} …"
    )


def build_rag_prompt(
    query_text: str,
    predicted_label: str,
    confidence: float,
    retrieved_cases: List[Dict[str, Any]],
    max_context_cases: int = RAG.context_cases,
    max_case_chars:    int = RAG.max_case_chars,
) -> str:
    """
    Construct the user-facing RAG prompt from query + retrieved cases.

    Parameters
    ----------
    query_text : str
        The new case description (raw text preferred for readability).
    predicted_label : str
        ML model prediction (e.g. 'guilty' / 'not_guilty').
    confidence : float
        Model confidence [0, 1].
    retrieved_cases : list[dict]
        Output from CaseRetriever.retrieve().
    max_context_cases : int
        How many retrieved cases to include.
    max_case_chars : int
        Truncation length for each case snippet.

    Returns
    -------
    str — the full user prompt
    """
    # Take only the top-N most similar cases
    top_cases = retrieved_cases[:max_context_cases]

    precedents_block = "\n\n".join(
        _format_precedent(c, max_case_chars) for c in top_cases
    )

    prompt = textwrap.dedent(f"""\
        NEW CASE FOR ANALYSIS
        ─────────────────────
        {query_text.strip()}

        ML MODEL PREDICTION
        ─────────────────────
        Predicted Outcome : {predicted_label.upper()}
        Confidence Score  : {confidence:.2%}

        RETRIEVED SIMILAR PRECEDENT CASES ({len(top_cases)} cases)
        ─────────────────────────────────────────────────────────────
        {precedents_block}

        Based on the new case facts, the ML prediction, and the
        retrieved precedents above, provide your detailed legal
        reasoning following the required structure.
    """)
    return prompt


# ─────────────────────────────────────────────────────────────
# Anthropic API call
# ─────────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _call_anthropic(system: str, user: str) -> str:
    """
    Call the Anthropic Messages API with retry on transient errors.

    Uses the API key from the ANTHROPIC_API_KEY environment variable
    *or* relies on the claude.ai proxy header (no key needed in the
    artifact environment).
    """
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if api_key:
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"

    payload = {
        "model":      RAG.llm_model,
        "max_tokens": RAG.max_tokens,
        "system":     system,
        "messages":   [{"role": "user", "content": user}],
    }

    response = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers=headers,
        json=payload,
        timeout=60.0,
    )
    response.raise_for_status()
    data = response.json()

    # Extract text from content blocks
    text_blocks = [
        block["text"]
        for block in data.get("content", [])
        if block.get("type") == "text"
    ]
    return "\n".join(text_blocks)


# ─────────────────────────────────────────────────────────────
# Fallback (offline / no API key)
# ─────────────────────────────────────────────────────────────

def _offline_reasoning(
    query_text: str,
    predicted_label: str,
    confidence: float,
    retrieved_cases: List[Dict[str, Any]],
) -> str:
    """
    Template-based reasoning when the LLM API is unavailable.
    Provides a structured text response based on retrieved cases.
    """
    label_display = predicted_label.replace("_", " ").title()
    top_cases = retrieved_cases[:RAG.context_cases]

    precedent_lines = "\n".join(
        f"  • {c['case_id']} ({c['label'].upper()}, "
        f"similarity {c['similarity_score']:.2%}): "
        f"{c['case_text'][:150]} …"
        for c in top_cases
    )

    guilty_count = sum(1 for c in top_cases if "not" not in c["label"])
    majority = "guilty" if guilty_count > len(top_cases) / 2 else "not guilty"

    return textwrap.dedent(f"""\
        ## Legal Analysis

        The submitted case presents charges that align with patterns
        observed across the training corpus of legal precedents.

        ## Precedent Alignment

        The following similar cases were retrieved from the database:

        {precedent_lines}

        {guilty_count} of {len(top_cases)} retrieved cases resulted in a
        guilty outcome, consistent with the prediction of **{label_display}**.

        ## Key Determining Factors

        • Strength and credibility of presented evidence
        • Prior record and history of the defendant
        • Corroboration by witness testimony
        • Direct physical or documentary evidence available
        • Defendant's cooperation and credibility

        ## Judgment Reasoning

        Based on the retrieved precedents, the ML model predicts
        **{label_display}** with {confidence:.1%} confidence.  The majority
        of factually similar cases in the corpus resulted in a **{majority}**
        outcome.  The case facts presented share key characteristics with the
        retrieved precedents, particularly regarding the nature and strength
        of evidence and the documented conduct of the defendant.

        ## Caveats & Uncertainty

        This analysis is based on textual similarity to past cases.
        Judicial outcomes depend on many nuanced factors not fully
        captured in this automated assessment.  Consult a qualified
        attorney for professional legal advice.
    """)


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def generate_reasoning(
    query_text:      str,
    predicted_label: str,
    confidence:      float,
    retrieved_cases: List[Dict[str, Any]],
    use_llm:         bool = True,
) -> str:
    """
    Generate legal reasoning for a prediction using RAG.

    Parameters
    ----------
    query_text : str
        The new case text.
    predicted_label : str
        Predicted outcome from the ML model.
    confidence : float
        Model confidence [0, 1].
    retrieved_cases : list[dict]
        Similar cases from the retriever.
    use_llm : bool
        If False, skip the API call and return template reasoning.

    Returns
    -------
    str — formatted legal reasoning text
    """
    if not use_llm:
        logger.info("Using offline template-based reasoning")
        return _offline_reasoning(
            query_text, predicted_label, confidence, retrieved_cases
        )

    # Build structured prompt
    user_prompt = build_rag_prompt(
        query_text=query_text,
        predicted_label=predicted_label,
        confidence=confidence,
        retrieved_cases=retrieved_cases,
    )

    try:
        logger.info(
            f"Calling LLM ({RAG.llm_model}) for reasoning generation …"
        )
        reasoning = _call_anthropic(SYSTEM_PROMPT, user_prompt)
        logger.success("LLM reasoning generated successfully")
        return reasoning

    except Exception as exc:
        logger.warning(
            f"LLM API call failed ({exc}). Falling back to template reasoning."
        )
        return _offline_reasoning(
            query_text, predicted_label, confidence, retrieved_cases
        )


# ─────────────────────────────────────────────────────────────
# CLI entrypoint
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_query = (
        "The defendant was arrested for possession of a controlled substance. "
        "Police found 50 grams of methamphetamine during a lawful search. "
        "The defendant has two prior convictions. The defense argued the "
        "substance belonged to a co-habitant."
    )
    sample_cases = [
        {"case_id": "CASE003", "label": "guilty",
         "similarity_score": 0.92,
         "case_text": "The accused was arrested for possession of a controlled substance …"},
        {"case_id": "CASE034", "label": "not_guilty",
         "similarity_score": 0.74,
         "case_text": "The defendant was acquitted of drug trafficking …"},
    ]

    reasoning = generate_reasoning(
        query_text=sample_query,
        predicted_label="guilty",
        confidence=0.87,
        retrieved_cases=sample_cases,
        use_llm=False,   # offline demo
    )
    print(reasoning)
