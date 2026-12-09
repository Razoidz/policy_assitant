"""Run every test question through the live API and write eval_results.csv.

  1. Start the API in one terminal:    uvicorn api:app
  2. In a second terminal:             python run_eval.py

Useful options:
  --runs 3      repeat the whole test 3 times to see how stable the answers are
  --questions   path to the question file (default: test_questions.csv)
  --expected    path to the reference answers (default: evals.txt)
"""
import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

FIELDS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
FAILURES = ("partially_correct", "incorrect", "wrong_refusal", "missed_refusal")


def norm_id(value: str) -> str:
    """'Q01', '01' and '1' all become '1', so ids match across files."""
    digits = re.sub(r"\D", "", value).lstrip("0")
    return digits or value.strip()


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def load_expected(path: str) -> dict[str, dict]:
    """Read the reference answers. evals.txt is not valid JSON, so use patterns."""
    text = Path(path).read_text(encoding="utf-8")
    starts = list(re.finditer(r'\{\s*"id"\s*:?\s*(\d+)', text))

    def field(block: str, key: str) -> str:
        found = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', block)
        return json.loads(f'"{found.group(1)}"') if found else ""

    expected = {}
    for i, match in enumerate(starts):
        block = text[match.start(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        answered = re.search(r'"answered"\s*:\s*(true|false)', block)
        pairs = re.findall(r'"doc_id"\s*:\s*"([^"]+)"\s*,\s*"section"\s*:\s*"([^"]+)"', block)
        expected[norm_id(match.group(1))] = {
            "question": field(block, "question"),
            "answered": answered.group(1) == "true" if answered else None,
            "answer": field(block, "answer"),
            "citations": {f"{doc}#{sec}" for doc, sec in pairs},
        }
    return expected


def load_questions(path: str) -> list[tuple[str, str]]:
    raw = Path(path).read_text(encoding="utf-8-sig")
    try:
        dialect = csv.Sniffer().sniff(raw[:2000], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(raw.splitlines(), dialect))
    header = [h.strip().lower() for h in rows[0]]
    if "id" in header and "question" in header:
        i, q, data = header.index("id"), header.index("question"), rows[1:]
    else:  # no recognisable header: assume the first two columns
        i, q, data = 0, 1, rows
    return [(r[i].strip(), r[q].strip()) for r in data if len(r) > max(i, q) and r[q].strip()]


def api_is_up(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "/health", timeout=10):
            return True
    except Exception:
        return False


def call_api(base: str, question: str, timeout: int = 90) -> tuple[int | None, dict]:
    body = json.dumps({"question": question}).encode("utf-8")
    request = urllib.request.Request(
        base + "/ask", data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"error": raw[:200]}
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return None, {"error": f"No valid response: {e}"}


def judge(status, data: dict, ref: dict | None) -> tuple[str, str]:
    """Suggest an outcome. Checks answered, citations and the numbers in the reference answer."""
    if status != 200:
        return "incorrect", f"API returned {status or 'no response'}: {data.get('error', '')}"
    if ref is None or ref["answered"] is None:
        return "", "No reference answer for this id; judge manually."

    got = {f"{c['doc_id']}#{c['section']}" for c in data.get("citations", [])}
    want = ref["citations"]

    if not ref["answered"]:
        if not data["answered"]:
            return "correct_refusal", ""
        return "missed_refusal", f"Answered although the documents do not cover it; cited {sorted(got)}."
    if not data["answered"]:
        return "wrong_refusal", f"Refused, but the answer is in {sorted(want)}."
    if not want & got:
        return "incorrect", f"Cited {sorted(got)} but the answer is in {sorted(want)}."

    problems = []
    if want - got:
        problems.append(f"Missing citations: {sorted(want - got)}.")
    missing = sorted(numbers(ref["answer"]) - numbers(data["answer"]))
    if missing:
        problems.append(f"Answer does not mention {missing}, which the reference answer includes.")
    return ("partially_correct", " ".join(problems)) if problems else ("correct", "")


def run_once(questions, base: str, expected: dict, delay: float) -> list[dict]:
    rows = []
    for n, (qid, question) in enumerate(questions):
        if n:
            time.sleep(delay)  # stay under free-tier rate limits
        start = time.perf_counter()
        status, data = call_api(base, question)
        elapsed = time.perf_counter() - start
        outcome, note = judge(status, data, expected.get(norm_id(qid)))

        ok = status == 200
        citations = []
        for c in (data.get("citations", []) if ok else []):
            ref = f"{c['doc_id']}#{c['section']}"
            if ref not in citations:
                citations.append(ref)
        rows.append({
            "id": qid, "question": question,
            "answered": str(data.get("answered")).lower() if ok else "",
            "answer": data.get("answer", "") if ok else "",
            "citations": ";".join(citations),
            "outcome": outcome, "notes": note,
        })
        print(f"  [{outcome or 'judge manually':17}] #{qid} ({elapsed:.1f}s) {question[:55]}")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="test_questions.csv")
    parser.add_argument("--expected", default="evals.txt")
    parser.add_argument("--base", default="http://127.0.0.1:8000", help="API address")
    parser.add_argument("--out", default="eval_results.csv")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between questions")
    args = parser.parse_args()

    if not api_is_up(args.base):
        sys.exit(f"Cannot reach the API at {args.base}.\nStart it first in another terminal: uvicorn api:app")

    expected = load_expected(args.expected) if Path(args.expected).exists() else {}
    if not expected:
        print(f"Note: {args.expected} not found, so outcomes cannot be suggested.")

    if Path(args.questions).exists():
        questions = load_questions(args.questions)
    elif expected:
        print(f"Warning: {args.questions} not found; using the questions in {args.expected}.")
        questions = [(i, e["question"]) for i, e in expected.items()]
    else:
        sys.exit(f"Cannot find {args.questions}.")

    for qid, question in questions:  # catch a changed question before it confuses the results
        ref = expected.get(norm_id(qid))
        if ref and ref["question"] and ref["question"].strip() != question:
            print(f"Warning: question {qid} differs from the reference file, so check the outcome by hand.")

    out = Path(args.out)
    all_runs = []
    for run in range(1, args.runs + 1):
        print(f"\nRun {run} of {args.runs}")
        rows = run_once(questions, args.base, expected, args.delay)
        all_runs.append(rows)
        write_csv(out if run == 1 else out.with_name(f"{out.stem}_run{run}{out.suffix}"), rows)

    rows = all_runs[0]
    counts = Counter(r["outcome"] for r in rows)
    print(f"\nWrote {out} ({len(rows)} rows) from run 1")
    print(f"Correct answers:  {counts['correct']}")
    print(f"Correct refusals: {counts['correct_refusal']}")
    print(f"Failures:         {sum(counts[o] for o in FAILURES)}  "
          f"{ {o: counts[o] for o in FAILURES if counts[o]} }")
    if counts[""]:
        print(f"Needs manual judgement: {counts['']}")

    if args.runs > 1:
        print("\nStability across runs:")
        for i, first in enumerate(rows):
            outcomes = [run[i]["outcome"] for run in all_runs]
            answers = {run[i]["answer"] for run in all_runs}
            if len(set(outcomes)) > 1:
                verdict = "OUTCOME VARIES"
            elif len(answers) > 1:
                verdict = "wording differs, same outcome"
            else:
                verdict = "identical"
            print(f"  #{first['id']:>3} {verdict:30} {outcomes}")

    print("\nOutcomes are suggestions. They check the answered flag, the citations and the numbers")
    print("in the reference answer, not the full wording. Read each answer and the notes, and")


if __name__ == "__main__":
    main()