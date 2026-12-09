import json
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from embedder import MODEL_NAME
from retriever import load_index, retrieve

LLM_MODEL = "gemini-3.5-flash-lite"
NOT_ANSWERED = "The policy documents do not contain information about this."

STRUCTURED_PROMPT = f"""You answer questions about company policies.
Use only the numbered context chunks provided. Do not use outside knowledge.
Each chunk is split into numbered sentences, written as chunk.sentence (for example 2.3).
If the context answers the question: set answered to true and write a short answer.
For every fact you used, add a citation giving the chunk number and sentence number.
Never write quotes yourself; only give the numbers.
For broad questions, summarise the key facts (numbers, deadlines) from every relevant
policy in the context.
If the context does not answer the question: set answered to false, set answer to
"{NOT_ANSWERED}", and return no citations."""


class Citation(BaseModel):
    chunk: int      # the chunk number
    sentence: int   # the sentence number inside that chunk


class LLMResult(BaseModel):
    answered: bool
    answer: str
    citations: list[Citation]


def sentences(hit: dict) -> list[str]:
    """Split a chunk into sentences, exactly as written in the policy (heading excluded)."""
    text = hit["text"]
    if hit.get("section"):
        text = text.split("\n\n", 1)[-1]  # drop the "Title > 4. Heading" line we added
    units = []
    for line in text.splitlines():
        line = line.strip().removeprefix("- ").strip()
        if line:
            units.extend(re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*(])", line))
    return units


def format_context(hits: list[dict]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        lines = [f"{i}.{j} {s}" for j, s in enumerate(sentences(hit), start=1)]
        blocks.append(f"[Chunk {i}]\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def ask_llm(question: str, client: genai.Client, hits: list[dict]) -> LLMResult:
    # Nothing relevant was retrieved, so skip the LLM call entirely
    if not hits:
        return LLMResult(answered=False, answer=NOT_ANSWERED, citations=[])

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=f"Context:\n{format_context(hits)}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(
            system_instruction=STRUCTURED_PROMPT,
            response_mime_type="application/json",
            response_schema=LLMResult,
            temperature= 0,
        ),
    )
    return response.parsed


def build_response(question: str, result: LLMResult, hits: list[dict]) -> dict:
    """Turn Gemini's output into the API contract. Quotes come from the policy text."""
    citations, seen = [], set()
    for c in result.citations:
        if not 1 <= c.chunk <= len(hits):
            continue  # Gemini named a chunk that doesn't exist
        hit = hits[c.chunk - 1]
        units = sentences(hit)
        if not hit.get("section") or not 1 <= c.sentence <= len(units):
            continue  # nothing citable there
        key = (c.chunk, c.sentence)
        if key in seen:
            continue
        seen.add(key)
        citations.append({
            "doc_id": hit["doc_id"],
            "section": hit["section"],
            "quote": units[c.sentence - 1],  # verbatim from the stored policy text
        })

    # No verified evidence means no answer
    if not result.answered or not citations:
        return {"question": question, "answered": False, "answer": NOT_ANSWERED, "citations": []}
    return {"question": question, "answered": True, "answer": result.answer, "citations": citations}


if __name__ == "__main__":
    load_dotenv()  # must run before genai.Client()
    collection = load_index()
    embedder = SentenceTransformer(MODEL_NAME)
    client = genai.Client()

    while question := input("\nQuestion (Enter to quit): ").strip():
        start = time.perf_counter()
        hits = retrieve(question, embedder, collection)
        print("RETRIEVED:", [(h["filename"], round(h["score"], 2)) for h in hits])
        result = ask_llm(question, client, hits)
        print(json.dumps(build_response(question, result, hits), indent=2, ensure_ascii=False))
        print(f"({time.perf_counter() - start:.1f}s)")