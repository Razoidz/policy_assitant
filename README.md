# Policy Assistant (RAG)

A small question-answering API over a company's HR/finance policy documents (the fictional
Kestrel Nova Ltd). Ask a question in plain English and get back an answer, with citations that
quote the policy word for word. If the policies don't cover the question, it says so.

```
POST /ask   {"question": "How much paternity leave do I get?"}
```

## Setup

You need Python 3.10 or newer and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate            # Windows PowerShell: .\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create a .env file in the project root and add your API key
#    GEMINI_API_KEY=your-key-here

# 4. Build the search index (reads ./policies, creates ./chroma_db)
python embedder.py

# 5. Start the API
uvicorn api:app
```

Try it (the interactive docs are also at http://127.0.0.1:8000/docs):

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How much paternity leave do I get?"}'
```

```powershell
# Windows PowerShell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" `
  -Body '{"question":"How much paternity leave do I get?"}'
```

If you change a policy file, run `python embedder.py` again. The index is not updated automatically.

## How it works

The workflow has two stages. Indexing runs separately and must be repeated after policy
documents change. The API loads the saved index and models once at startup; each `/ask`
request then follows the query path below.

```text
INDEXING (run with `python embedder.py` initially and whenever policies change)

  +------------------+    +----------------------+    +---------------------------+
  | policies/**/*.md | -> | loader.py            | -> | chunker.py                |
  | policy documents |    | read and clean text  |    | split by section; keep    |
  +------------------+    +----------------------+    | heading and source info  |
                                                       +-------------+-------------+
                                                                     |
                                                                     v
                                                     +---------------------------+
                                                     | Embed chunks locally with |
                                                     | BAAI/bge-small-en-v1.5    |
                                                     +-------------+-------------+
                                                                     |
                                                                     v
                                                     +---------------------------+
                                                     | Save vectors, text, and   |
                                                     | metadata in ./chroma_db   |
                                                     +---------------------------+

SERVING (start with `uvicorn api:app`; loads the saved index and models at startup)

  +----------------------+    +----------------------+    +----------------------+
  | POST /ask            | -> | Embed question and   | -> | Search saved Chroma  |
  | validate request    |    | retrieve top chunks  |    | index                |
  +----------------------+    +----------------------+    +----------+-----------+
                                                                    |
                                                                    v
                                                   +---------------------------+
                                                   | Any chunk score >= 0.5?  |
                                                   +-------------+-------------+
                                                                 |
                                           +---------------------+---------------------+
                                           |                                           |
                                          NO                                          YES
                                           |                                           |
                                           v                                           v
                              +------------------------+             +---------------------------+
                              | Return refusal         |             | Gemini returns a          |
                              | answered: false        |             | structured answer and    |
                              +------------------------+             | sentence citations       |
                                                                     +-------------+-------------+
                                                                                   |
                                                                                   v
                                                                     +---------------------------+
                                                                     | Answer supported by valid |
                                                                     | policy citation(s)?       |
                                                                     +-------------+-------------+
                                                                                   |
                                                   +-------------------------------+----------------+
                                                   |                                                |
                                                  NO                                               YES
                                                   |                                                |
                                                   v                                                v
                                      +------------------------+                  +--------------------------+
                                      | Return refusal         |                  | Build response with      |
                                      | answered: false        |                  | exact policy text quotes |
                                      +------------------------+                  +------------+-------------+
                                                                                                |
                                                                                                v
                                                                                  +--------------------------+
                                                                                  | Return answer and        |
                                                                                  | verified citations       |
                                                                                  +--------------------------+
```

The API also exposes `GET /health` and FastAPI's interactive documentation at `/docs`.
Invalid requests return `422`; internal or provider failures return `500` with an error
response rather than being presented as a policy refusal.

| File | Job |
|---|---|
| `loader.py` | Reads the `.md` files and cleans them |
| `chunker.py` | Splits documents into section-sized chunks and records `doc_id` and `section` |
| `embedder.py` | Embeds the chunks and stores them in Chroma |
| `retriever.py` | Embeds a question and returns the closest chunks |
| `generator.py` | Asks Gemini, then turns its reply into the response format |
| `api.py` | The FastAPI app: `/health`, `/ask` and the error handling |
| `evaluate.py` | Retrieval-only check: is the right passage among the retrieved chunks? |
| `run_eval.py` | Runs the test questions through the live API and writes a results file |
| `results.csv` | Results for the 15 test questions |

## Models used

| Purpose | Model | Where it runs |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions) | Locally, via `sentence-transformers` |
| Answering | `gemini-3.5-flash-lite` | Google's Gemini API |

## Design choices

**How documents are split.** Each policy is split at its headings, so one chunk is normally one
numbered section (for example "4. Accommodation"). A section longer than 1,000 characters is
split further with 150 characters of overlap, so a rule is less likely to be separated from its
exception. Every chunk starts with its heading path, such as
`Business Travel Policy > 4. Accommodation`, so a bare sentence like "Notify your manager before
10:00" still carries its topic when it is searched. The section number is stored as well,
because the answer's citations need it. The 10 policies produce 58 chunks: 48 numbered sections
plus one small title chunk per document.

**Embedding model.** `bge-small-en-v1.5` is free, runs on a laptop, keeps the documents on the
machine, and accepts 512 tokens, which fits our chunks. Questions are embedded with the
instruction prefix that bge models are trained for. Vectors are normalised and compared by
cosine similarity in Chroma, a vector store that saves to a local folder and needs no server.

**How many chunks are retrieved.** The 8 closest chunks, keeping only those with a similarity of
at least 0.5. I started with 5, but questions that need two policies (for example claiming a taxi
fare, which involves both the travel and expense policies) lost the second policy. At 8, the
right passage was among the retrieved chunks for all 15 answerable questions in my retrieval
check (`evaluate.py`), and ranked first for 14 of them.

**How refusal works.** There are three layers, because no single one is enough:

1. If no chunk reaches the 0.5 similarity cutoff, Gemini isn't called and the answer is
   `answered: false`.
2. Gemini is told to use only the numbered chunks and to answer `answered: false` when they don't
   contain the answer. This layer matters most: in testing, "How many days of leave do pets get?"
   scored 0.715 against the annual leave policy, higher than some correct matches, so a
   similarity cutoff alone cannot reject it.
3. The code checks every citation. An answer with no valid citation is turned into
   `answered: false`, so nothing is returned as an answer without evidence.

**Quotes are verbatim.** Gemini never writes a quote. Each chunk is shown to it as numbered
sentences, and it replies only with the chunk and sentence numbers it used. The code then copies
that sentence from the stored policy text. This is why the `**bold**` markers are kept in the
text: the quote then matches the source file character for character. An earlier version let
Gemini write the quote, and it sometimes dropped the markers.

**Errors.** Bad input (missing, empty, or over 1,000 characters, or not valid JSON) returns `422`;
an internal failure (such as the Gemini call failing or taking longer than 30 seconds) returns
`500`. Both use the body `{"error": "..."}`. A failure never returns `200` with
`answered: false`, so a crash cannot be mistaken for a refusal. Every response is
`application/json`.

## Response format

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "Fathers and partners receive 10 working days of paternity leave at full pay.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive **10 working days** of paternity leave at full pay."
    }
  ]
}
```

When the policies don't cover the question: `"answered": false`, the answer
`"The policy documents do not contain information about this."` and `"citations": []`.

## Evaluation

`results.csv` has one row per test question, with the columns `id`, `question`, `answered`,
`answer`, `citations`, `outcome` and `notes`. I ran the 15 questions through the assistant and
judged each outcome myself.

| Result | Count |
|---|---|
| Correct answers | 11 |
| Correct refusals | 3 |
| Failures | 1 (partially correct) |

`run_eval.py` is the evaluation script. It runs all the questions in `test_questions.csv`
through the live API (start `uvicorn api:app` first, then `python run_eval.py`), compares each
result with the reference answers in `evals.txt`, and writes `eval_results.csv`. Use `--runs 3`
to repeat the test and see which questions change between runs. `results.csv` is the final,
hand-checked file; `eval_results.csv` is the script's raw output and never overwrites it. The
script's outcomes are only suggestions: it checks the answered flag, the citations and the
numbers in the reference answer, not the full wording, so I read every answer myself.
**The one failure is question 4** ("Which days am I expected to be in the office?"), marked
`partially_correct`. The policy gives two facts in the same section: hybrid staff work from the
office at least 2 days per week, and Tuesday and Thursday are anchor days. The first run returned
both, but later runs returned only the anchor days. `results.csv` records the shorter answer.
The Gemini call uses temperature 0, but Google documents that this makes output mostly
deterministic, not fully deterministic, so a new run may differ slightly from `results.csv`.
I have not measured how often each question varies.

Problems found and fixed during development:

- Retrieving 5 chunks missed the second policy on two-policy questions. Fixed by retrieving 8.
- The first cleaning step removed `<`, `>` and `_` from the text, which changed the meaning
  of rules such as "leave < 5 days". Fixed by cleaning only formatting markers.
- Gemini rewrote quotes and dropped the bold markers. Fixed by having it cite sentence numbers.
- Not fixed: Gemini sometimes cites only one of two relevant sentences in the same section
  (question 4), which makes an answer incomplete. Possible fixes are asking it to include every
  sentence that states a fact, or adding a second pass that checks for omitted facts.

## Things to note

- **The first `pip install` is large**, because `sentence-transformers` installs PyTorch. The
  first `python embedder.py` also downloads the embedding model (roughly 130 MB). After that,
  embedding runs offline; only the Gemini call needs the internet.
- **Startup takes a few seconds** while the embedding model loads. It loads once, not per request.
- **Free-tier Gemini data.** Google's free tier may use submitted content to improve its
  products. The policy documents here are fictional, but check Google's terms before using
  confidential documents.
- **Rate limits.** The free tier is rate limited; running many questions quickly can return a
  `500`. `run_eval.py` waits 2 seconds between questions for this reason.
- **The 0.5 cutoff is a rough filter**, not a guarantee. Off-topic questions that resemble a
  policy topic reach Gemini, and the prompt rejects them.
- **Header chunks can't be cited.** The small title chunk of each policy has no section number, so
  it is never used as a citation.
- **Scope.** English text, `.md` files only, and a collection of about 10 documents. Chroma and
  the retrieval settings would need revisiting for a much larger collection.
- **Secrets.** `.env` is listed in `.gitignore`. Create it locally and never commit your API key.

## Less common technologies

- **Chroma**: a vector database that runs inside the Python process and saves to the
  `chroma_db/` folder. No server or account is needed.
- **sentence-transformers with `BAAI/bge-small-en-v1.5`**: a small open-source embedding model
  that runs locally on the CPU.
- **Gemini structured output**: Gemini is given a JSON schema and must reply in that shape,
  so the code never has to parse free text.
- **FastAPI and uvicorn**: the web framework and server. FastAPI checks the request body and
  generates the interactive docs page at `/docs`.
- **python-dotenv**: loads the API key from `.env` so it never appears in the code.
