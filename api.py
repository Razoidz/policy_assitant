from dotenv import load_dotenv
from fastapi import FastAPI
from google import genai
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from embedder import MODEL_NAME
from generator import ask_llm, build_response
from retriever import load_index, retrieve

load_dotenv()  # reads GEMINI_API_KEY from .env

app = FastAPI(title="Policy Assistant")

# Loaded once when the server starts, not on every request
collection = load_index()
model = SentenceTransformer(MODEL_NAME)
client = genai.Client()


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    hits = retrieve(request.question, model, collection)
    result = ask_llm(request.question, client, hits)
    return build_response(request.question, result, hits)