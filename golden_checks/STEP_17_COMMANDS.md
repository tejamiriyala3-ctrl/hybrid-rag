# Step 17 checks: the dashboard

Open a terminal (VS Code: **Terminal -> New Terminal**) and start with:

```bash
cd "/Users/suryamiriyala/Desktop/Final 6 projects /Hybrid Rag"
```
Run each command on its own line, without the text after a `#`, because your terminal passes it on as part of the command.

## 1. The tests (free)
Expect `102 passed`: the dashboard's and the web service's.
```bash
./golden_checks/10b_dashboard_tests.sh
```

## 2. Start the web service (terminal 1, leave it running)
```bash
./golden_checks/09a_api_start.sh
```

## 3. Start the dashboard (terminal 2)
It opens http://localhost:8501 in your browser.
```bash
./golden_checks/10a_dashboard_start.sh
```

## What to try
- Click one of the **Try one** questions, or type your own and press Enter. A question takes 20 to 60 seconds.
- Click a numbered citation in the answer: the page jumps to that source and it lights up.
- Open **Show the whole passage** on a source to read the full chunk.
- The rings show the confidence by part. A dashed ring means that part was unknown (not zero).
- Under the sources, switch between **Claim check**, **Compare searches** and **Run details**.
  - In **Compare searches**, choose which searches to show and switch between **Before reranking** and **After reranking**. Highlighted chunks were found by only one search. This costs no free-model request.
  - **Write both answers** asks the answer model twice (hybrid and dense): about 4 free-model requests each.
- Ask "What is the attention mechanism in a transformer?" to see a refusal: no answer, the closest passages, and where to look.
- The sidebar keeps your earlier questions. Click one to see it again without asking again.
- You can also share a question in the address: `http://localhost:8501/?q=Why does overfitting happen?`

## Settings (all optional, in `.env`)
`API_URL` (where the web service is) and `DASHBOARD_EXAMPLES` (your own example questions, separated by `;`).

Screenshots and a short animation of the dashboard, captured from the real system answering from the public
sample (not your notes), are in `docs/screenshots/`.
