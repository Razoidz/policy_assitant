import logging

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer
from starlette.exceptions import HTTPException as StarletteHTTPException

from embedder import MODEL_NAME
from generator import ask_llm, build_response
from retriever import load_index, retrieve

load_dotenv()  # reads GEMINI_API_KEY from .env
logger = logging.getLogger("policy_assistant")

MAX_QUESTION_LENGTH = 1000
LLM_TIMEOUT_SECONDS = 30  # give up on Gemini after this long and return a 500

app = FastAPI(title="Policy Assistant")

# Loaded once when the server starts, not on every request
collection = load_index()
model = SentenceTransformer(MODEL_NAME)
client = genai.Client(http_options=types.HttpOptions(timeout=LLM_TIMEOUT_SECONDS * 1000))  # milliseconds


class AskRequest(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is empty")
        return value  # returned unchanged, so the response echoes exactly what was sent


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


@app.middleware("http")
async def require_json_requests(request: Request, call_next):
    """Requests with a body must declare Content-Type: application/json."""
    if request.method in ("POST", "PUT", "PATCH"):
        content_type = request.headers.get("content-type", "")
        if content_type.split(";")[0].strip().lower() != "application/json":
            return error(422, "Content-Type must be application/json.")
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    if any(e["type"] == "json_invalid" for e in exc.errors()):
        return error(422, "Invalid request: the body is not valid JSON.")
    return error(422, f"Invalid request: 'question' must be a non-empty string "
                      f"of at most {MAX_QUESTION_LENGTH} characters.")


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    # Unknown route (404), wrong method (405), and so on: same {"error": ...} shape
    return error(exc.status_code, str(exc.detail))


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    logger.exception("Unhandled error")
    return error(500, "Internal failure. Please try again.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    try:
        hits = retrieve(request.question, model, collection)
        result = ask_llm(request.question, client, hits)
        if result is None:
            raise RuntimeError("The model returned an unreadable response.")
        return build_response(request.question, result, hits)
    except Exception:
        # A failure must be an error status, never 200 with answered=false
        logger.exception("Failed to answer question")
        return error(500, "Internal failure. The model provider may be unavailable.")