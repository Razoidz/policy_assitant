import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

from embedder import MODEL_NAME
from retriever import load_index, retrieve

LLM_MODEL = "gemini-3.5-flash-lite"
NOT_FOUND = "I couldn't find that in the policies."

SYSTEM_PROMPT = f"""You answer questions about company policies.
Use only the context provided. Name the source file you used.
If the context does not answer the question, reply exactly: {NOT_FOUND}"""


def answer(question: str, client: genai.Client, hits: list[dict]) -> str:
    if not hits:
        return NOT_FOUND
    context = "\n\n".join(f"[{h['filename']}]\n{h['text']}" for h in hits)
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=f"Context:\n{context}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return response.text


if __name__ == "__main__":
    load_dotenv()
    # Load everything once, so each question only pays for search + LLM
    collection = load_index()
    embedder = SentenceTransformer(MODEL_NAME)
    client = genai.Client()  # reads GEMINI_API_KEY from the environment

    while question := input("\nQuestion (Enter to quit): ").strip():
        start = time.perf_counter()
        hits = retrieve(question, embedder, collection)
        print(answer(question, client, hits))
        print(f"({time.perf_counter() - start:.1f}s)")