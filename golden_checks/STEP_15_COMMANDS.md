# Step 15 checks: comparing the chunking strategies (fixed, structure, semantic)

Open a terminal (VS Code: **Terminal -> New Terminal**) and start with:

```bash
cd "/Users/suryamiriyala/Desktop/Final 6 projects /Hybrid Rag"
```

The report is built **only from saved results** (`evaluation/runs/`). It asks no question and makes
no request, so it is free. The expensive runs are separate and can be spread over several days.

## 1. Retrieval comparison (about a cent, no free-model requests)
Runs retrieval for all three strategies, then prints and saves the comparison.

```bash
./golden_checks/08a_strategy_retrieval_all.sh
```

## 2. Full runs, one strategy at a time (70 to 150 free requests each)
Correctness, faithfulness and citation accuracy need the answer and judge models. Run each
strategy when you have the quota; split one over days with `--only` if it runs out.

```bash
./golden_checks/08b_strategy_full_run.sh fixed
./golden_checks/08b_strategy_full_run.sh structure
./golden_checks/08b_strategy_full_run.sh semantic
# if a run stops (the free requests ran out), run the rest later:
./golden_checks/08b_strategy_full_run.sh fixed --only g20 g21 g22
```

## 3. The comparison report (free, as often as you like)
```bash
./golden_checks/08c_strategy_report.sh                   # full runs
./golden_checks/08c_strategy_report.sh --mode retrieval  # retrieval-only runs
```
It prints the report and saves it in `evaluation/reports/` (numbers and question ids only).

## Reading the report
- **Decision rule** (written before any numbers): compare each pair on correctness, then
  faithfulness, then retrieval relevance. The first metric where one strategy is ahead by a range
  that excludes zero decides the pair. If nothing separates the leaders, the one that shows the
  model the least text wins, and the report says it was a tie broken by cost.
- **A range that includes 0 is noise.** With 34 answerable questions one question moves a number
  by about 3 points.
- **Warnings** appear when different models answered or judged under different strategies, or when
  the saved runs used different settings.
- Run the **test split** once, at the very end, and only for the strategy you chose:
  `.venv/bin/python -m hybrid_rag.metrics --split test --strategy <name>` (it asks you to type `test`).
