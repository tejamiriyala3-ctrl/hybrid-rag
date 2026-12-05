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
| `01_code_tests.sh` | **Normal test.** Do the code and its checks still work? Expect `513 passed`. | Free |
| `02_check_golden_file.sh` | **The question file is sound:** counts per kind and split, every evidence snippet found exactly once, every piece of evidence reachable by all three chunking strategies, pages covered. Then lists every dev question with its answer and evidence for review. | Free |
| `03a_dev_retrieval.sh` | **Dev set, retrieval only.** For each chunking strategy, does dense, keyword and hybrid search put the evidence near the top? | Free (question embeddings are saved) |
| `03b_dev_retrieval_rerank.sh` | **Dev set, retrieval plus reranking.** What does the reranker change, and how do the best scores of unanswerable questions compare with answerable ones (the refusal threshold)? | About 1 cent |
| `04a_dev_answers.sh` | **Dev set, full answers.** Answered or refused, evidence among the 5 chunks, a cited chunk holds it, invalid citation numbers. | About 34 free-model requests |
| `04b_dev_answers_confidence.sh` | **Dev set, full answers with the judge and confidence.** Also checks that each citation supports its claim, and scores retrieval, citation coverage and completeness. | About 68 free-model requests |
| `05a_test_retrieval.sh` | **Test set (held out), retrieval only.** Asks you to confirm first. | Free |
| `05b_test_answers_confidence.sh` | **Test set (held out), full answers with confidence.** Asks you to confirm first. | About 34 free-model requests |
| `06a_metrics_retrieval_only.sh` | **Step 14, dev set, retrieval relevance only.** Share of the required evidence found in the 5 chunks, rank of the first, and whether the gate would refuse the no-answer questions. Saved and compared with the previous run. | Free plus a quarter of a cent |
| `06b_metrics_dev_full.sh` | **Step 14, dev set, the full suite.** Correctness, faithfulness, citation accuracy and retrieval relevance per kind of question, saved in `evaluation/runs/` and compared with the previous dev run. | Between 70 and 150 free-model requests in all (14 were used for 3 answers in a first check); split with `--only` |
| `06c_metrics_judge_test.sh` | **Step 14, the correctness judge test.** Six hand-made answers with a known right grade. Run it before trusting the correctness numbers. | 1 free-model request |
| `07_metrics_test.sh` | **Step 14, test set (held out), the full suite.** The command asks you to type `test` first. | About 20 questions' worth (add `--retrieval-only` to make it free) |
| `08a_strategy_retrieval_all.sh` | **Step 15, retrieval comparison.** Runs retrieval for fixed, structure and semantic chunking, then prints and saves the comparison report. | About a cent |
| `08b_strategy_full_run.sh` | **Step 15, one strategy's full run** (usage: `./08b_strategy_full_run.sh fixed`). Saved for the report; the three can be run on different days. | 70 to 150 free-model requests per strategy |
| `08c_strategy_report.sh` | **Step 15, the comparison report.** Reads only the saved results: no question is asked, no request made. | Free |
| `09a_api_start.sh` | **Step 16, start the web service** on http://127.0.0.1:8000 (interactive docs at `/docs`). | Free until you ask a question |
| `09b_api_try.sh` | **Step 16, try the running service:** health, documents and one question. | About 4 free-model requests |
| `09c_api_tests.sh` | **Step 16, the service's own tests.** Pretend models, no network. Expect `42 passed`. | Free |
| `10a_dashboard_start.sh` | **Step 17, start the dashboard** on http://localhost:8501 (the web service must be running). | Free until you ask a question |
| `10b_dashboard_tests.sh` | **Step 17, the dashboard's and the service's tests.** Pretend services, no network. Expect `102 passed`. | Free |

Free-model requests: each OpenRouter key from a different account allows 50 a day, and the allowance
resets at 05:30 IST. If it runs out, the finished questions are still printed. Use `--only`
with question ids to split a big run across days.

The four Step 14 commands, with what to look at in each, are in [STEP_14_COMMANDS.md](STEP_14_COMMANDS.md). The Step 15 commands are in [STEP_15_COMMANDS.md](STEP_15_COMMANDS.md) the Step 16 (web service) commands in [STEP_16_COMMANDS.md](STEP_16_COMMANDS.md) and the Step 17 (dashboard) commands in [STEP_17_COMMANDS.md](STEP_17_COMMANDS.md).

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
  is found in scripts 03 to 05. Scripts 06 and 07 (Step 14) score the share of required evidence
  groups found, so a multi-hop question needs all its pieces.
- **Step 14 saves each run** in `evaluation/runs/` and compares it with the previous run of the
  same split, mode and chunking strategy. Run `06c` first, then `06a` after every change.
- **Misspelt pages.** A miss on a question tagged `misspelt-source` may come from typos in
  your notes (for example "decent" for "descent" or "adargard").
- **A verdict from the judge is an opinion, not proof.** The confidence score orders answers
  and shows weak spots; it is not the chance that an answer is right.
