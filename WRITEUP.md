# Write-up: failures, improvements and limitations

## Where the assistant failed

**Question 4 ("Which days am I expected to be in the office?") is marked `partially_correct`.**
The policy states two facts in section 1: hybrid staff are in the office at least 2 days a week,
and Tuesday and Thursday are anchor days. The first run returned both. Later runs returned only
the anchor days, so `results.csv` records the shorter answer. The cause is in the generation
step, not retrieval: the right chunk was retrieved, and Gemini chose to cite one of the two
sentences. The output varied between runs even with temperature 0, which Google documents as
"mostly deterministic", not fully deterministic.

**Problems found during development, now fixed:**

- Retrieving 5 chunks lost the second policy on questions that need two (for example claiming a
  taxi fare). Retrieving 8 fixed it.
- My first text cleaning removed `<` and `>`, which changed rules such as "leave < 5 days".
- Gemini rewrote quotes and dropped the bold markers. It now cites sentence numbers and the code
  copies the quote from the policy text.

**Weakness I worked around but did not remove:** the similarity score cannot tell an off-topic
question from a related one. "How many days of leave do pets get?" scored 0.715 against the
annual leave policy, higher than some correct matches. Refusals therefore depend on the prompt,
and on the check that an answer with no valid citation is turned into a refusal.

## What I would improve

1. **Completeness.** Tell Gemini to cite every sentence that states a fact it uses, or add a
   second pass that checks the answer for omitted facts. This targets the question 4 failure.
2. **Measure stability.** Run every question 5 to 10 times and report how often each one
   changes. I have not done this, so I don't know how many other questions are unstable.
3. **Harder refusal tests.** My refusal questions (pensions, a dog in the office, stock options)
   are easy. I would add near-misses, such as asking about a policy detail that does not exist,
   and consider a reranker or a relevance check before answering.
4. **A larger, independent test set.** The 15 questions were written against these same
   policies. Real users will phrase things differently, so the results are probably optimistic.
5. **Stronger evaluation.** `run_eval.py` compares citations only. It should also check that the
   key facts appear in the answer text.
6. **Production basics.** Authentication, rate limiting, request logging, a retry for temporary
   provider failures, and pinned package versions in `requirements.txt`.

## Known limitations

- **Single questions only.** There is no conversation memory, so a follow-up such as "and for
  part-time staff?" fails.
- **Small and narrow.** English Markdown files only, about 10 documents. Settings such as the
  top 8 chunks and the 0.5 cutoff were tuned on a small set and may not transfer to a larger
  collection.
- **No awareness of versions or conflicts.** Each policy states a version and effective date,
  which the system ignores. If two documents disagreed, it would not notice.
- **Arithmetic.** Question 12 asks what the employee owes on a NGN 300,000 certification. The
  answer states the 50% repayment rule but not the resulting amount (NGN 150,000). I judged it
  correct because the rule and citations were right; a stricter grader may disagree.
- **Citations are single sentences.** The sentence splitter is a simple pattern and could split
  wrongly at abbreviations (not seen in these policies). The small title chunk of each policy
  has no section number, so it can never be cited.
- **Index updates are manual.** After changing a policy, `python embedder.py` must be run again.
- **Free-tier Gemini.** It is rate limited, may use submitted content to improve Google's
  products, and the chosen model may change or be retired.
- **Not deterministic.** The same question can produce a differently worded or less complete
  answer on another run.
