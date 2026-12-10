from sentence_transformers import SentenceTransformer

from embedder import MODEL_NAME
from retriever import MIN_SCORE, QUERY_PREFIX, load_index

TOP_K = 8

# Each test: (question, [(expected file, phrase that must appear in the chunk), ...])
# An empty list means the policies do NOT cover the question.
# A HIT needs EVERY (file, phrase) pair to appear somewhere in the top results.
TEST_SET = [
    # Reworded questions (no shared keywords with the policy)
    ("What do I do if I'm ill and can't come in?",
     [("02_sick_leave_policy.md", "before 10:00")]),
    ("Do I need a doctor's note if I'm off for three days?",
     [("02_sick_leave_policy.md", "more than 2 consecutive working days")]),
    ("What happens if my laptop gets stolen?",
     [("06_it_equipment_and_security_policy.md", "within 24 hours")]),
    ("Can I put a beer on my expenses at a client dinner?",
     [("05_expense_reimbursement_policy.md", "alcohol is not reimbursable")]),
    ("Do I have to pay back my course fees if I quit?",
     [("07_learning_and_development_policy.md", "50%** of the cost")]),
    ("I'm a senior grade. Do I get paid for working extra hours?",
     [("10_working_hours_and_overtime_policy.md", "time off in lieu")]),
    ("Which days must hybrid staff come into the office?",
     [("03_remote_and_hybrid_work_policy.md", "tuesday and thursday")]),
    ("Someone gave me a present worth NGN 30,000. What now?",
     [("09_code_of_conduct_gifts_policy.md", "declared to compliance within 5 working days")]),

    # Specific numbers and deadlines
    ("How many sick days do I get a year?",
     [("02_sick_leave_policy.md", "10 paid sick days")]),
    ("How much leave after more than five years of service?",
     [("01_annual_leave_policy.md", "25 working days")]),
    ("By when must carried-over leave be used?",
     [("01_annual_leave_policy.md", "31 march")]),
    ("What's the maximum hotel price per night abroad?",
     [("04_business_travel_policy.md", "usd 180 per night")]),
    ("How many weeks of maternity leave?",
     [("08_parental_leave_policy.md", "16 weeks")]),
    ("How long must my password be?",
     [("06_it_equipment_and_security_policy.md", "12 characters")]),

    # Needs two policies at once
    ("How do I claim back a taxi fare from a business trip?",
     [("04_business_travel_policy.md", "taxis"),
      ("05_expense_reimbursement_policy.md", "30 days")]),

    # Not covered: should be rejected
    ("How many days of leave do pets get?", []),
    ("What is the office dress code?", []),
    ("Who won the football match yesterday?", []),
]


def main() -> None:
    collection = load_index()
    model = SentenceTransformer(MODEL_NAME)

    answerable = hits = top1 = 0
    covered_top, uncovered_top = [], []

    for question, expected in TEST_SET:
        vec = model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
        # Ask Chroma directly so we see ALL scores, even ones below MIN_SCORE
        found = collection.query(query_embeddings=[vec.tolist()], n_results=TOP_K)
        results = [
            (m["filename"], text.lower(), 1 - d)
            for m, text, d in zip(found["metadatas"][0], found["documents"][0],
                                  found["distances"][0])
        ]
        top_file, _, top_score = results[0]

        if not expected:
            uncovered_top.append(top_score)
            status = "OK  " if top_score < MIN_SCORE else "LEAK"  # LEAK reaches the LLM
            detail = f"top score {top_score:.3f} ({top_file})"
        else:
            answerable += 1
            covered_top.append(top_score)
            # For each expected pair, find the best-scoring chunk that contains it
            matches = []
            for file, phrase in expected:
                matches.append(next(
                    (i for i, (f, t, s) in enumerate(results) if f == file and phrase in t), None))
            found_all = all(m is not None for m in matches)
            hits += found_all
            top1 += results[0][0] in [f for f, _ in expected] and any(
                phrase in results[0][1] for _, phrase in expected)
            if not found_all:
                status, detail = "MISS", f"top result was {top_file} ({top_score:.3f})"
            else:
                worst = min(results[i][2] for i in matches)
                status = "HIT " if worst >= MIN_SCORE else "LOW "  # LOW: cutoff would drop it
                detail = f"best match at rank {min(matches) + 1}, score {worst:.3f}"

        print(f"[{status}] {question}\n         {detail}")

    print(f"\nHit rate @ {TOP_K}: {hits}/{answerable}   (right passage retrieved)")
    print(f"Top-1 accuracy:   {top1}/{answerable}   (right passage ranked first)")
    print(f"Lowest score among covered questions:   {min(covered_top):.3f}")
    print(f"Highest score among uncovered questions: {max(uncovered_top):.3f}")
    print(f"Current MIN_SCORE: {MIN_SCORE}  (ideally between those two numbers)")


if __name__ == "__main__":
    main()