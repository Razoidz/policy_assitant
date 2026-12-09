import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from chunker import build_chunks
from loader import load_md_directory

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def embed_chunks(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
    texts = [c["text"] for c in chunks]
    # normalize_embeddings=True means a dot product equals cosine similarity
    return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)


if __name__ == "__main__":
    chunks = build_chunks(load_md_directory("./policies"))
    if not chunks:
        raise SystemExit("No chunks found. Check the ./policies folder.")

    model = SentenceTransformer(MODEL_NAME)
    vectors = embed_chunks(chunks, model)

    db = chromadb.PersistentClient(path="chroma_db")
    # Rebuild from scratch so old or deleted chunks don't linger
    if "policies" in [c.name for c in db.list_collections()]:
        db.delete_collection("policies")
    collection = db.create_collection("policies", metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=vectors.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[
            {
                "filename": c["filename"],
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],    # e.g. 04_business_travel_policy
                "section": c["section"],  # e.g. "4" ("" if the chunk has no numbered heading)
            }
            for c in chunks
        ],
    )

    print(f"Stored {collection.count()} chunks in Chroma")