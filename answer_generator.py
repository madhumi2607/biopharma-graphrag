"""
answer_generator.py — Generate answers with built-in hallucination detection.

Two-step process:
  1. Generate answer using retrieved context (graph + vector)
  2. Verify every claim against the knowledge graph

This is the hallucination detector bonus feature!
"""
import json
import re
from openai import OpenAI
from config import OPENAI_API_KEY, LLM_MODEL, OLLAMA_BASE_URL


def get_llm_client():
    if OLLAMA_BASE_URL:
        return OpenAI(base_url=f"{OLLAMA_BASE_URL}/v1", api_key="ollama")
    return OpenAI(api_key=OPENAI_API_KEY)


# ════════════════════════════════════════════
# Step 1: Answer Generation
# ════════════════════════════════════════════

ANSWER_PROMPT = """You are a biomedical research assistant powered by a Drug-Disease-Gene knowledge graph.

Use the following retrieved context to answer the user's question. The context includes:
- Knowledge graph connections (entities and their relationships)
- Graph analysis results (shared genes, drug repurposing paths)
- Relevant PubMed research snippets

RULES:
1. Only use information from the provided context — do NOT hallucinate
2. Clearly state the evidence chain when making claims (e.g., "Drug A → Gene X → Disease B")
3. Distinguish between strong evidence (high confidence, multiple sources) and weak evidence
4. If the context doesn't contain enough info, say so honestly
5. For drug repurposing suggestions, always add a disclaimer about clinical validation
6. Format your answer with clear sections when appropriate
7. When mentioning specific relationships, note the confidence score if available

CONTEXT:
{context}

USER QUESTION: {question}

Provide a thorough, evidence-based answer:"""


def generate_answer(question: str, formatted_context: str) -> str:
    """Generate an answer using the LLM with retrieved context."""
    client = get_llm_client()

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a biomedical GraphRAG assistant. You answer questions "
                    "about drug-disease-gene interactions using a knowledge graph. "
                    "Be precise, cite your evidence, and flag uncertainty."
                )
            },
            {
                "role": "user",
                "content": ANSWER_PROMPT.format(
                    context=formatted_context,
                    question=question
                )
            }
        ],
        temperature=0.3,
        max_tokens=1500
    )

    return response.choices[0].message.content


# ════════════════════════════════════════════
# Step 2: Hallucination Detection
# ════════════════════════════════════════════

HALLUCINATION_PROMPT = """You are a biomedical fact-checker. Your job is to verify claims in an AI-generated answer against the provided source context.

For EACH factual claim in the answer, determine:
1. SUPPORTED — the claim is directly backed by the context
2. PARTIALLY_SUPPORTED — the claim is loosely related to context but adds unsupported details
3. NOT_SUPPORTED — the claim has no basis in the provided context
4. CONTRADICTED — the claim directly contradicts the context

Return ONLY valid JSON in this format:
{{
  "claims": [
    {{
      "claim": "Metformin targets AMPK",
      "verdict": "SUPPORTED",
      "evidence": "Context states: Metformin activates AMPK signaling",
      "confidence": 0.95
    }},
    {{
      "claim": "AMPK is linked to 15 diseases",
      "verdict": "NOT_SUPPORTED",
      "evidence": "No specific number mentioned in context",
      "confidence": 0.1
    }}
  ],
  "overall_score": 0.85,
  "summary": "Most claims are well-supported. One numerical claim lacks evidence."
}}

ANSWER TO VERIFY:
{answer}

SOURCE CONTEXT:
{context}
"""


def check_hallucinations(answer: str, context: str) -> dict:
    """
    Verify the generated answer against the source context.
    Returns a detailed hallucination report.
    """
    client = get_llm_client()

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise fact-checker. Return only valid JSON."
                },
                {
                    "role": "user",
                    "content": HALLUCINATION_PROMPT.format(
                        answer=answer[:2000],
                        context=context[:3000]
                    )
                }
            ],
            temperature=0.1,
            max_tokens=1500
        )

        content = response.choices[0].message.content.strip()
        content = re.sub(r"^```json\s*", "", content)
        content = re.sub(r"\s*```$", "", content)

        report = json.loads(content)
        return report

    except Exception as e:
        print(f"Hallucination check error: {e}")
        return {
            "claims": [],
            "overall_score": -1,
            "summary": f"Hallucination check failed: {str(e)}"
        }


def generate_answer_with_verification(question: str, formatted_context: str) -> dict:
    """
    Full pipeline: generate answer → check for hallucinations → return both.
    """
    # Step 1: Generate
    answer = generate_answer(question, formatted_context)

    # Step 2: Verify
    hallucination_report = check_hallucinations(answer, formatted_context)

    # Step 3: Add warning badges to answer if needed
    score = hallucination_report.get("overall_score", -1)
    if score >= 0:
        if score >= 0.8:
            trust_badge = "🟢 High confidence — claims well-supported by evidence"
        elif score >= 0.5:
            trust_badge = "🟡 Medium confidence — some claims need verification"
        else:
            trust_badge = "🔴 Low confidence — multiple unsupported claims detected"
    else:
        trust_badge = "⚪ Verification unavailable"

    return {
        "answer": answer,
        "trust_badge": trust_badge,
        "trust_score": score,
        "hallucination_report": hallucination_report,
        "context_used": formatted_context[:500] + "..."  # truncated for display
    }
