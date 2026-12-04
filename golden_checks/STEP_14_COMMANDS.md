# Step 14 checks: correctness, faithfulness, citation accuracy, retrieval relevance

Open a terminal (VS Code: **Terminal -> New Terminal**) and start with:

```bash
cd "/Users/suryamiriyala/Desktop/Final 6 projects /Hybrid Rag"
```

## Retrieval relevance
Free, and needs no judge. Look at the `evidence`, `all found` and `MRR` columns.

```bash
./golden_checks/06a_metrics_retrieval_only.sh
```

## Correctness, faithfulness and citation accuracy
All three come from one command, because the judge grades them together. Start with the
small run of 4 questions (about 14 free requests). Look at the `correct`, `faithful` and
`cited ok` columns.

```bash
./golden_checks/06b_metrics_dev_full.sh --only g01 m02 a08 n02 --no-compare
```

## All four on every dev question
This takes between 70 and 150 free requests, so run it only when you have the quota.

```bash
./golden_checks/06b_metrics_dev_full.sh --no-compare
```

## Correctness judge test (optional)
Checks how far to trust the correctness number. Costs 1 free request.

```bash
./golden_checks/06c_metrics_judge_test.sh
```

## Notes
- Each run is saved in `evaluation/runs/` and compared with the previous run of the same
  split, mode and chunking strategy. Add `--no-compare` to skip the comparison, or `--no-save`
  to skip saving.
- Step 14's own code tests (free, expect `30 passed`):
  `.venv/bin/python -m pytest tests/test_metrics.py -q`
- Do not run `07_metrics_test.sh` until the very end: it uses the held-out test questions
  and asks you to type `test` first.
- The free-request allowance resets at 05:30 IST. If a run stops because it ran out, the
  finished questions are still scored and saved; run the rest later with `--only` and the
  ids it did not reach.
