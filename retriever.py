import chromadb
from sentence_transformers import SentenceTransformer

from embedder import MODEL_NAME

MIN_SCORE = 0.5  # trial value, tune with your own questions

# bge models work well when short questions get this instruction (chunks don't)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_index() -> chromadb.Collection:
    try:
        return chromadb.PersistentClient(path="chroma_db").get_collection("policies")
    except Exception:
        raise SystemExit("Index not found. Run `python embedder.py` first.")

def retrieve(question: str, model: SentenceTransformer,
             collection: chromadb.Collection, top_k: int = 8) -> list[dict]:
    query = model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
    found = collection.query(query_embeddings=[query.tolist()], n_results=top_k)
    # Chroma returns cosine distance, so similarity = 1 - distance
    return [{**meta, "text": text, "score": 1 - distance}
            for text, meta, distance in zip(found["documents"][0],
                                            found["metadatas"][0],
                                            found["distances"][0])
            if 1 - distance >= MIN_SCORE]


if __name__ == "__main__":
    collection = load_index()
    model = SentenceTransformer(MODEL_NAME)

    while question := input("\nQuestion (Enter to quit): ").strip():
        for r in retrieve(question, model, collection):
            print(f"\n[{r['score']:.3f}] {r['filename']} ({r['chunk_id']})")
            print(r["text"][:300])