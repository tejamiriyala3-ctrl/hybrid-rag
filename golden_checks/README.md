# Checking the golden question set

Ready-made scripts to test and evaluate the 60 golden questions (`evaluation/golden.jsonl`),
so you can run them whenever you like. Each script says in its first lines what it is for.

## How to run
Open a terminal (VS Code: **Terminal -> New Terminal**) and run, for example:

```bash
cd "/Users/suryamiriyala/Desktop/Final 6 projects /Hybrid Rag"
./golden_checks/01_code_tests.sh
```

The scripts work from any folder (they find the project themselves). Extra options can be
added at the end, for example `./golden_checks/04a_dev_answers.sh --only g01 g03 m02`.
If a script says "permission denied", run `chmod +x golden_checks/*.sh` once.

## The scripts

| Script | What it checks | Cost |
|---|---|---|
| `01_code_tests.sh` | **Normal test.** Do the code and its checks still work? Expect `355 passed`. | Free |
| `02_check_golden_file.sh` | **The question file is sound:** counts per kind and split, every evidence snippet found exactly once, every piece of evidence reachable by all three chunking strategies, pages covered. Then lists every dev question with its answer and evidence for review. | Free |
| `03a_dev_retrieval.sh` | **Dev set, retrieval only.** For each chunking strategy, does dense, keyword and hybrid search put the evidence near the top? | Free (question embeddings are saved) |
| `03b_dev_retrieval_rerank.sh` | **Dev set, retrieval plus reranking.** What does the reranker change, and how do the best scores of unanswerable questions compare with answerable ones (the refusal threshold)? | About 1 cent |
| `04a_dev_answers.sh` | **Dev set, full answers.** Answered or refused, evidence among the 5 chunks, a cited chunk holds it, invalid citation numbers. | About 34 free-model requests |
| `04b_dev_answers_confidence.sh` | **Dev set, full answers with the judge and confidence.** Also checks that each citation supports its claim, and scores retrieval, citation coverage and completeness. | About 68 free-model requests |
| `05a_test_retrieval.sh` | **Test set (held out), retrieval only.** Asks you to confirm first. | Free |
| `05b_test_answers_confidence.sh` | **Test set (held out), full answers with confidence.** Asks you to confirm first. | About 34 free-model requests |

Free-model requests: your two OpenRouter keys allow 100 a day in total, and the allowance
resets at 05:30 IST. If it runs out, the finished questions are still printed. Use `--only`
with question ids to split a big run across days.

## Dev set and test set
- **Dev (40 questions)** is the working set. Use scripts 03 and 04 every time you change
  something: a prompt, a weight, the refusal threshold, the chunk sizes.
- **Test (20 questions)** is the final exam. Run scripts 05 **once, at the very end**.
  Never change anything because of what they show. If you do tune on it, those questions
  become dev questions and you need new test questions.
- The test questions are: `g02 g04 g09 g12 g13 g14 g15 g19 g20 g24`, `m01 m04 m08 m09`,
  `n01 n03 n04`, `a01 a03 a04` (g = lookup, m = multi-hop, n = no answer, a = ambiguous).

## Reading the results
- **Small sample.** One dev question is about 3 percentage points and one test question is 5.
  Treat differences of a few points as noise.
- **Multi-hop and ambiguous questions** count as found when any one piece of their evidence
  is found, until Step 14 adds proper scoring.
- **Misspelt pages.** A miss on a question tagged `misspelt-source` may come from typos in
  your notes (for example "decent" for "descent" or "adargard").
- **A verdict from the judge is an opinion, not proof.** The confidence score orders answers
  and shows weak spots; it is not the chance that an answer is right.
