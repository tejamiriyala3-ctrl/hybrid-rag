# Hybrid RAG project: learning log

## Step 1: Multi-format document loader

Plan item: Phase 1, item 1

### Part A: Before building

#### What we're building
A program that reads Markdown, text, HTML and PDF files and turns each into **clean text with labels** saying where it came from.

#### Why
- **Everything depends on it.** If the text comes out messy, search and answers will be poor too.
- **Citations need the labels.** To cite "setup guide, page 3" later, we must capture that now.
- **Chunking needs headings.** One method in step 2 splits documents by section.
- **Keeping originals saves rework.** We can re-process the documents without uploading them again.

#### The key design decision
We won't merge a file into one big block of text. We'll keep **one record per section** (or per PDF page), so headings and page numbers aren't lost:

```
{
  "doc_id": "a1b2c3",
  "source_file": "setup-guide.pdf",
  "section_heading": null,
  "page_number": 3,
  "text": "To configure the service..."
}
```

#### Procedure
1. **One-time setup:** a Python 3.13 virtual environment (an isolated space for this project's libraries), the folder structure, and Git with a `.gitignore` file that keeps secrets and the course Word file off GitHub.
2. **Store** an untouched copy of each file in `data/raw/`.
3. **Detect** the file type and send it to the matching reader.
4. **Extract** text, headings and page numbers.
5. **Clean** extra spaces and leftover clutter.
6. **Save** the records to `data/processed/`.
7. **Test** with a small sample of each format.

#### Tools
| Job | Tool | What we get |
|---|---|---|
| Markdown | Plain Python | Headings from `#` lines (ignoring `#` inside code blocks) |
| Text | Plain Python | Text only, no headings or pages |
| HTML | `beautifulsoup4` | Headings; menus and scripts removed |
| PDF | `pypdf` | Text and page numbers |
| File ID | `hashlib` (built in) | A fingerprint of the file's contents, so the same file isn't loaded twice |
| Output | JSONL | A text file with one record per line |
| Testing | `pytest` | Automatic checks that each reader works |

#### Limits
- **PDF headings:** PDFs usually don't give reliable heading information, so the heading is left empty rather than guessed.
- **Scanned PDFs:** pages that are only images need text recognition (OCR), which is left out.
- **PDF library:** `PyMuPDF` often extracts text better, but its AGPL license puts conditions on how you share your code. That is why `pypdf` was chosen.

#### Done when
All four formats load with correct labels, loading a file twice creates no duplicate, and the tests pass. This step has **no chunking, search or AI models**.

#### Changes noted
- No changes to Step 1.
- Documents: option A, an open-source project's documentation (HTTPX).
- The plan's LLM and embedding models will be replaced.
- Each numbered item in the plan is one step.

### Part B: After building (interview questions)

1. **Design:** Why does the loader save one record per section or page instead of one block of text per file? What would suffer later if we merged it all?
2. **Storage:** You rename a file without changing its contents and load it again. What happens, and why? And why do we keep a copy of the original file?
3. **Cleaning:** In Markdown, why are code blocks left exactly as they are while the surrounding text is cleaned? Why does this matter for technical documentation?

Status: not answered yet.

## Step 2: Configurable chunking

Plan item: Phase 1, item 2

### Part A: Before building

#### What we're building
A tool that cuts documents into smaller pieces, called **chunks**, in three switchable ways. Each chunk records which way made it.

#### Why
- **Search returns pieces, not whole files.** The 156 records from Step 1 are uneven: 34 are under 200 characters and 13 are over 2,000.
- **Size matters.** Big chunks mix topics; tiny ones lose context.
- **No method always wins**, so we build three and compare them in Phase 4.

#### The three strategies
| Strategy | Where it cuts | Strength | Weakness |
|---|---|---|---|
| **Fixed-size** (baseline) | Every set number of characters | Simple and predictable | Can cut through sentences or code |
| **Structure-aware** | At headings, then paragraphs, then lines | Follows the author's layout | Uneven sizes; PDF and text files have no heading labels |
| **Semantic** | Where the topic changes | Follows meaning | Needs a model; slower |

**Overlap** repeats the end of one chunk at the start of the next, so context isn't lost at the cut. Semantic chunking uses **embeddings**: numbers representing meaning, so we can tell when neighbouring sentences stop being similar.

#### The key design decision
Many records contain code blocks. Structure-aware and semantic chunking keep each block whole, splitting only very large ones between lines. Fixed-size cuts anywhere, because it is the baseline we compare against.

#### Procedure
1. Rebuild each document's text from the Step 1 records, noting where each section and page starts.
2. Run the chosen strategy. For semantic: split into sentences and code blocks, embed each, and cut where similarity drops sharply.
3. Label each chunk with its ID, file, strategy, order, heading, page, length and position in the document. A chunk takes the heading and page where it starts.
4. Save each strategy's chunks separately, so later duplicate removal doesn't mix them up.
5. Add a command to choose strategy, size and overlap.
6. Test, then compare chunk counts and sizes.

#### Tools
| Job | Tool |
|---|---|
| Fixed-size | Plain Python |
| Structure-aware | `langchain-text-splitters` for long paragraphs, plus our code-block handling |
| Semantic | Our own code plus the embedding model |
| Testing | `pytest` with a fake embedding function, so tests need no model |

Not in this step: storing embeddings, search or duplicate removal.

#### Changes noted
- **Embedding model:** `openai/text-embedding-3-small` through OpenRouter. The key is read from `OPENROUTER_API_KEY` in a local `.env` file. Tests use a fake embedding function.
- **A (accepted):** full heading paths, such as "Third Party Packages > Plugins > Hishel".
- **B (accepted):** code blocks in HTML files are marked, so they are protected like Markdown code.
- **C (accepted):** loading an edited file replaces its old version.
- **Starting settings:** chunk size 800 characters, overlap 100.
- The learning PDFs can be public on GitHub.
- **Rule:** pause and ask when an API key is needed, with guidance.
- The answer-writing model (LLM) is still to be chosen.
- Keep every step in this one document instead of a separate document per step.

### Part B: After building (interview questions)

1. **Strategies:** Fixed-size splits 27 code blocks, while the other two split only 2. Why do we still keep fixed-size, and what does overlap do for it?
2. **Semantic chunking:** How does it decide where to cut, and why is the cut-off based on each document's own differences instead of one fixed number?
3. **Data design:** Each chunk records its strategy and its position in the document, and each strategy saves to its own file. Why will this matter for duplicate removal and testing later?

Status: not answered yet.

## Step 3: Embeddings, vector store and BM25 index

Plan item: Phase 1, item 3

### Part A: Before building

#### What we're building
A program that takes the chunks from Step 2 and puts them into **two search indexes**:

- **Vector index:** each chunk becomes an **embedding**, a list of 1,536 numbers representing its meaning, saved in a vector database with its labels.
- **BM25 index:** a keyword index over the same chunks.

#### Why
- **Meaning search** can match "how long does it wait before giving up on a server?" to the timeouts page, even when the words differ.
- **Keyword search** is strong on exact names such as `ConnectTimeout`, `SSL_CERT_FILE` or `max_keepalive_connections`.
- **Phase 2 combines them**, which is the "hybrid" in this project.
- **They must stay in sync.** Results are combined by chunk ID, so both indexes need the same chunks with the same text.

#### Procedure
1. Read one strategy's chunks.
2. Embed them in batches through OpenRouter.
3. Only after every embedding succeeds, replace that strategy's stored collection. A failed run leaves the old one untouched.
4. Store for each chunk: ID, embedding, text, source file, chunk index, section heading, strategy and character count. Also keep the document ID, heading path, page number and position, for citations later.
5. Build the BM25 index from the chunks held in the vector database, so the two cannot drift apart.
6. Check that the stored IDs and texts match the chunk file, and report tokens used and cost.
7. Test with a fake embedding function, so tests cost nothing.

#### The key design decisions
- **One pair of indexes per strategy**, so the Phase 4 comparison stays fair.
- **Splitting text for BM25:** lowercase, and keep technical names both whole and in parts. `max_keepalive_connections` can then be found by its full name or by "keepalive".
- **Comparing meaning:** use cosine similarity, which Step 4's duplicate limit of 0.95 is based on.

#### Tools
| Job | Tool |
|---|---|
| Embeddings | `openai/text-embedding-3-small` through OpenRouter (code from Step 2) |
| Vector database | ChromaDB (suggested) or Qdrant |
| Keyword index | `rank-bm25` |
| Testing | `pytest` |

**Cost:** about 370,000 characters across the three strategies, roughly 93,000 tokens, or about 0.002 US dollars. The existing API key is used.

#### Not in this step
Searching (Phase 2) and duplicate removal (Step 4).

#### Done when
Each strategy has both indexes holding exactly the chunks in its file, running it twice creates no duplicates, and the tests pass.

#### Decisions to make
1. **Vector database:** ChromaDB 1.5.9 (named in the plan, runs from a local folder, adds 60 packages) or Qdrant client 1.20.0 (adds 8 packages). Both resolve on Python 3.13 and use the Apache 2.0 license.
2. **Suggested change A:** keep a sentence ending in ":" with the code block that follows it. Today they are separated in 10 structure chunks and 9 semantic chunks; 9 and 8 of these pairs would fit within 800 characters.
3. **Suggested change B:** put the heading path in front of each chunk when indexing it. The stored text stays unchanged.

#### Changes noted
- **Interview format (from this step on):** still 3 questions, now 2 scenario-based and 1 normal, all about the step just built.
- **Vector database:** ChromaDB.
- **A (accepted):** a sentence ending in ":" stays with its code block. This changed Step 2's structure-aware and semantic chunking.
- **B (accepted):** the heading path is added when indexing; the stored text is unchanged.

### Part B: After building (interview questions)

1. **Scenario:** You re-chunk the documents with a new chunk size, then your OpenRouter credits run out halfway through indexing. What do the two indexes contain now, how would you find out, and why was it built this way?
2. **Scenario:** One user searches for "keepalive". Another asks "how long before it gives up on a server?". Which index would you expect to serve each one well, and why?
3. **Normal:** Why is the heading path added when a chunk is indexed, but left out of the stored text?

Status: not answered yet.

## Step 4: Chunk deduplication

Plan item: Phase 1, item 4

### Part A: Before building

#### What we're building
A check that runs before chunks are stored: if a chunk is **nearly identical** to one already accepted (cosine similarity above 0.95), it is skipped and **recorded** as a duplicate.

**Cosine similarity** measures how close two embeddings point: 1.0 means the same direction, and lower values mean the meanings are further apart.

#### Why
- Copies can fill the top search results with the same passage, pushing out other useful ones.
- Step 1 skips identical files and replaces an edited file with the same name. A renamed **and** edited copy, or a paragraph repeated across files, still gets through.

#### What your data shows today
| Strategy | Highest similarity | Pairs above 0.95 | Pairs above 0.90 |
|---|---|---|---|
| Fixed-size | 0.906 | 0 | 1 |
| Structure-aware | 0.918 | 0 | 4 |
| Semantic | 0.939 | 0 | 4 |

At 0.95, **no chunk will be skipped** in the current documents. The step protects against documents added later.

**Why not lower the limit:** the closest pair (0.939) is two examples from the quickstart page. One catches `HTTPError`; the other catches `RequestError` and `HTTPStatusError`. Both are worth keeping.

#### Procedure
1. Embed the chunks, as in Step 3.
2. Go through them in a fixed order: file name, then position. The first copy is kept.
3. Compare each chunk with those already accepted in this run. Comparing with the old stored index would make every chunk match itself.
4. Store only accepted chunks. BM25 is built from the database, so skipped chunks stay out of it too.
5. Write a report per strategy: the skipped chunk, the chunk it duplicates and the similarity.
6. Update the sync check: every chunk must be either indexed or in the report.
7. Because each run rebuilds the index, a skipped copy returns if the original is removed or changed.
8. Test with fake embeddings, including a near-copy that must be skipped and a similar pair that must be kept.

#### The key design decisions
- **Per strategy:** chunks from different strategies are never compared.
- **Limit:** 0.95, adjustable with a command option.

#### Tools
| Job | Tool |
|---|---|
| Comparing embeddings | `numpy` (already installed with ChromaDB) |
| Testing | `pytest` |

**Cost:** the comparison is free because it reuses the embeddings. Rebuilding the indexes costs about 0.002 US dollars, as before.

#### Not in this step
Searching (Phase 2).

#### Done when
Near-copies are left out of both indexes and listed in the report, running twice gives the same result, and the tests pass.

#### Decisions to make
1. **Suggested change A:** also skip chunks whose text is exactly the same apart from spacing, even under different headings. The heading path added in Step 3 can lower their similarity. The second copy's heading is then not indexed.
2. **Suggested change B:** list close calls (0.90 to 0.95) in the report without skipping them, so you can review what the limit lets through.
3. **Suggested change C:** a demonstration with a lightly edited copy of one page, in a temporary folder, to see real chunks being skipped.

#### Changes noted
- **A (accepted):** chunks with the same text apart from spacing are skipped, under any heading.
- **B (accepted):** close calls (0.90 to 0.95) are listed in the report and kept.
- **C (accepted):** a demonstration, run with `scripts/demo_dedup.py`.

### Part B: After building (interview questions)

1. **Scenario:** In the demonstration, fixed-size chunking skipped every copied chunk for similar meaning, with scores from 0.996 down to 0.958. Structure-aware chunking found chunks with exactly the same text. Why were they different, and what might happen with a much longer page?
2. **Scenario:** Nothing is skipped in your documents, so a teammate suggests lowering the limit to 0.90. What would change, and how would you use the close-call list to decide?
3. **Normal:** Anything above 0.95 is already skipped. Why is a separate "same text" rule still useful?

Status: not answered yet.

## Step 5: Dense retrieval

Plan item: Phase 2, item 1

### Part A: Before building

#### What we're building
A search that takes a question and returns the **10 chunks closest to it in meaning**, ranked by cosine similarity. It is called **dense** retrieval because it compares embeddings.

#### Why
- It is the meaning-based half of hybrid search. It can find the right passage even when the question uses different words.
- Later steps add keyword search (Step 6), combine the two (Step 7) and rerank the results (Step 8).

#### What your data shows
Four sample questions against the current indexes. The table shows where the expected page ranked.

| Question topic | Fixed-size | Structure-aware | Semantic |
|---|---|---|---|
| Timeouts | 1st | 1st | 2nd |
| Limiting connections | 1st | 1st | 2nd |
| Using a proxy | 1st | 1st | 2nd |

- The best result on the expected topics scored only 0.32 to 0.57.
- "What is the capital of France?" still returned 10 chunks, with a best score of 0.13 or lower.
- Four questions are too few to say which strategy is better.

#### Procedure
1. Reject an empty question, or a result count below 1, before any paid call.
2. Check that the embedding model is the one stored with the index. Vectors from different models cannot be compared.
3. Embed the question as typed. Chunks were embedded with their heading path in front; questions have none.
4. Ask ChromaDB for the closest chunks. It returns a distance; similarity is 1 minus that distance.
5. Return each result with its rank, score, chunk ID, source, heading, page and text. Steps 6 and 7 will use the same format.
6. Test with fake embeddings, and compare ChromaDB's results with an exact calculation, because its search is approximate.

#### The key design decision
**No minimum score.** In the samples, the best structure-aware result for timeouts (0.38) scored lower than the 10th result for the proxy question (0.45), so a fixed cut-off could hide good matches. Saying "I don't know" is handled in later steps.

#### Tools
| Job | Tool |
|---|---|
| Vector search | ChromaDB (already installed) |
| Embedding the question | `openai/text-embedding-3-small` through OpenRouter |
| Testing | `pytest` with fake embeddings |

**Cost:** a tiny fraction of a cent per question. No new library or API key.

#### Not in this step
Keyword search, combining results, reranking and writing answers. The answer-writing model is not needed yet.

#### Done when
A question returns up to 10 ranked chunks with scores and sources, the results match the exact calculation, and the tests pass.

#### Decisions to make
1. **Suggested change A:** a starter set of about 10 questions, each tied to an expected page and a short piece of its text. It reports how often each strategy finds that text in the top 10, and can be re-used after Steps 6 to 8.
2. **Suggested change B:** search structure-aware chunks by default, with an option to choose another strategy or compare all three.
3. **Suggested change C:** a command that takes a question and prints the ranked chunks.

#### Changes noted
- **A (accepted):** a starter set of 10 answerable questions and 1 without an answer, in `evaluation/starter_questions.jsonl`. Run it with `python -m hybrid_rag.evaluation`. The questions are drafts until reviewed.
- **B (accepted):** structure-aware chunks are searched by default; `--strategy` chooses another or all.
- **C (accepted):** `python -m hybrid_rag.retrieval "your question"`.

### Part B: After building (interview questions)

1. **Scenario:** You change the embedding model in `.env` and ask a question without rebuilding the index. What happens, and why was it designed that way?
2. **Scenario:** After a later step, the test report still finds 9 of 10 answers in the top 10, but MRR rises from 0.73 to 0.85. What changed, and why would that matter if only the best few chunks are used to write an answer?
3. **Normal:** Why does each test answer point to a page and a snippet of text instead of a chunk ID?

Status: not answered yet.

## Step 6: Keyword retrieval (BM25)

Plan item: Phase 2, item 2

### Part A: Before building

#### What we're building
A search that runs the same question through the BM25 index built in Step 3 and returns the **10 chunks with the highest keyword score**, in the same result format as Step 5.

**How BM25 scores:** a chunk scores higher when it contains words from the question, and more so when those words are rare across all chunks, repeated in that chunk, and the chunk is short.

#### Why
- Exact function names, setting names and error codes matter in technical documents, and meaning search can miss them.
- It needs no API call: it runs on your computer and costs nothing.

#### What your data shows
Plain BM25 on the 10 answerable test questions. Each cell shows answers found in the top 10, then MRR.

| Strategy | Dense (Step 5) | BM25 as built | BM25 without common words |
|---|---|---|---|
| Fixed-size | 9, 0.730 | 6, 0.525 | 7, 0.531 |
| Structure-aware | 8, 0.592 | 5, 0.420 | 6, 0.458 |
| Semantic | 8, 0.589 | 3, 0.300 | 4, 0.325 |

- **BM25 alone is weaker** on this set, which is mostly questions in everyday wording.
- **Exact names work well.** The questions naming `NetRCAuth`, `SSL_CERT_DIR` and `PRE_MAC_LENGTH_TOO_LONG` ranked first with fixed-size and structure-aware chunks.
- **Common words mislead it.** In the structure-aware index, "how" carries more weight (3.36) than "timeout" (2.66).
- **Plurals are separate words:** "timeout" appears in 16 chunks and "timeouts" in 10.
- **Semantic chunking split an error from its fix.** BM25 ranked the chunk naming the error 1st, but the fix is in the next chunk, ranked 50th.
- **Correction:** earlier I said keyword search might not fix the Unix socket question. Plain BM25 ranked it 4th with fixed-size chunks, though it missed it with the other two.
- **Found by dense or BM25 without common words:** fixed-size 10, structure-aware 8, semantic 8. This is the most that combining the two top 10 lists could contain, not a combined result.

#### Procedure
1. Reject an empty question, or a result count below 1.
2. Split the question with the same function used for the chunks.
3. Score every chunk with BM25.
4. Leave out chunks that score 0 because they share no word with the question. Fewer than 10 results, or none, is possible.
5. Return each result with its rank, score and chunk details.
6. Test exact names, a question with no matching words, ordering and limits.

#### The key design decision
BM25 scores are **not comparable** with similarity scores, or even between questions: the question with no answer still scored 8.59. Step 7 will therefore combine the two searches by rank, not by score.

#### Tools
| Job | Tool |
|---|---|
| Keyword search | `rank-bm25` (already installed), with its default settings |
| Testing | `pytest` |

**Cost:** nothing. Changing how words are split needs no new embeddings.

#### Not in this step
Combining the two searches (Step 7) and reranking (Step 8).

#### Done when
A question returns its ranked keyword results, the test report shows dense and keyword search, and the tests pass.

#### Decisions to make
1. **Suggested change A:** ignore common words such as "the", "how" and "a", in both chunks and questions, using a general list that keeps words like "get" and "no". The measured gain is one question per strategy.
2. **Suggested change B:** treat plural and singular as the same word. Not suggested yet: the test was mixed (MRR up for fixed-size, slightly down for structure-aware, unchanged for semantic).
3. **Suggested change C:** a search command option for dense, keyword or both, showing the question words that matched, and a test report with both searches side by side.

#### Changes noted
- **A (accepted):** common words are ignored in keyword search, in both chunks and questions. "no", "not" and "get" are kept.
- **B (not taken for now):** plural and singular stay separate words, because the test was mixed. Revisit in Phase 4.
- **C (accepted):** `--search dense`, `keyword` or `both` (dense is the default), matched words, and both searches in the test report.
- The test questions are unchanged.
- **Built results:** structure-aware keyword MRR is 0.450, not the 0.458 measured before building, because the final list keeps "without" and one question ranked 4th instead of 3rd. The list was not changed to match. The question with no answer now scores 6.3 to 6.9.

### Part B: After building (interview questions)

1. **Scenario:** A teammate adds "no" and "not" to the list of ignored words to tidy up the results. Which kind of question could now go wrong, and why?
2. **Scenario:** A teammate wants to combine the two searches by adding each chunk's similarity score to its BM25 score, for example 0.54 plus 29.3. What would go wrong?
3. **Normal:** Why must the chunks and the question be split into words by the same function?

Status: not answered yet.

## Step 7: Fusion (Reciprocal Rank Fusion)

Plan item: Phase 2, item 3

### Part A: Before building

#### What we're building
A search that merges the dense and keyword results into **one ranked list**. This is **hybrid search**.

#### How Reciprocal Rank Fusion (RRF) works
Each chunk gets points for its **rank** in each list: weight / (60 + rank). The points are added, and a chunk missing from a list gets nothing from it. 60 is the standard constant.

With weights of 0.7 for dense and 0.3 for keyword:

| Chunk | Calculation | Score |
|---|---|---|
| 1st in dense only | 0.7 / 61 | 0.0115 |
| 15th in dense and 3rd in keyword | 0.7 / 75 + 0.3 / 63 | 0.0141 |

The second chunk wins: RRF **rewards chunks that both searches find**.

#### Why
- A chunk can stand out by meaning, by exact words or by both. Fusion considers both.
- It produces the 20 candidates that Step 8 will rerank down to 5.

#### What a trial on your test questions shows
Each cell: answers in the top 10, MRR, and answers among the 20 candidates (out of 10).

| Strategy | Dense only | Weights 0.7 / 0.3 | Weights 0.5 / 0.5 |
|---|---|---|---|
| Fixed-size | 9, 0.730, 10 | 8, 0.629, 10 | 8, 0.629, 10 |
| Structure-aware | 8, 0.592, 10 | 7, 0.575, 10 | 7, 0.575, 8 |
| Semantic | 8, 0.589, 9 | 8, 0.449, 9 | 7, 0.471, 9 |

- **Fusion scored below dense search on this set**, at every weight tried (0.3 / 0.7 was also tried).
- It helped when keyword search also found the answer: the Unix socket question rose from 13th to 6th with fixed-size chunks.
- It hurt when keyword search missed the answer: with fixed-size chunks, the retry question fell from 1st to 8th.
- Keyword search found no answer in its top 20 that dense search lacked in its top 20.
- Ten questions are too few to choose weights. They were not adjusted, and neither was the constant 60.

#### What the weights mean
At 0.7 / 0.3, a chunk found **only** by keyword search can never reach the 20 candidates, because its best score (0.3 / 61 = 0.0049) is below the 20th dense chunk's (0.7 / 80 = 0.0088). Keyword search then only changes the order of chunks dense search found. It can add its own chunks once its weight is above about 0.43.

#### Procedure
1. Check the question and the weights: not negative, and not both zero.
2. Take the top 20 from dense search and from keyword search on the same chunk strategy.
3. Score every chunk by its ranks and sort, breaking ties by chunk ID.
4. Keep up to 20 candidates and show the top 10, with each chunk's dense and keyword rank.
5. Test with hand-calculated scores, one empty list, and weights of 1 and 0, which must reproduce a single search.

#### The key design decision
Fusion uses **ranks, not raw scores**. Its score only orders results; it does not say whether the documents contain an answer.

#### Tools
Plain Python and `pytest`. No new library. A question costs the same as a dense search.

#### Not in this step
Reranking (Step 8) and writing answers.

#### Done when
A question returns one merged list, the test report includes hybrid search, and the tests pass.

#### Decisions to make
1. **Suggested change A:** default weights of 0.7 dense and 0.3 keyword, adjustable with an option.
2. **Suggested change B:** take 20 results from each search and keep 20 candidates for Step 8.
3. **Suggested change C:** a `--search hybrid` option showing both ranks, hybrid columns in the test report, and dense search staying the default for now.

#### Changes noted
- No changes requested: **A, B and C** were applied as suggested.
- The weights are set with one option, `--dense-weight` (0.7 by default); keyword search gets the rest.
- The test report now also counts answers in the top 20 for every search. Run it with `--search all` (the default), `dense`, `keyword` or `hybrid`.
- **Built results match the trial:** hybrid scored below dense search on this set, and held the same number of answers among its 20 candidates.
- The test questions are unchanged.

### Part B: After building (interview questions)

1. **Scenario:** A teammate wants the system to answer "I don't know" whenever the top hybrid score is below 0.015. Why would that not work?
2. **Scenario:** Dense search ranks an answer 1st, but the hybrid list places it 8th. How can that happen?
3. **Normal:** Why are 20 results taken from each search when the command shows only 10?

Status: not answered yet.

## Step 8: Reranking

Plan item: Phase 2, item 4

### Part A: Before building

#### What we're building
A second pass over the search results. A **reranker** reads the question together with each of the **20 candidates**, scores how relevant each one is, and keeps the **best 5**.

#### Why
- Dense search compares two embeddings made separately. A **cross-encoder** reads the question and the chunk together, so it can judge relevance more precisely.
- It is slower per chunk, so it checks only the 20 candidates.
- Its score is the first that judges relevance directly. Confidence scoring and "I don't know" will build on it later.

**The cost:** only 5 chunks go to the answer writer. An answer the reranker places below 5th is lost for that question.

#### The room for improvement
Answers found for the 10 test questions. "Possible" is the most a reranker could reach, because it can only reorder the candidates.

| Candidates | Strategy | In top 5 now | Possible in top 5 |
|---|---|---|---|
| Dense search | Fixed-size | 8 | 10 |
| Dense search | Structure-aware | 7 | 10 |
| Dense search | Semantic | 7 | 9 |
| Hybrid 0.7 / 0.3 | Fixed-size | 6 | 10 |
| Hybrid 0.7 / 0.3 | Structure-aware | 7 | 10 |
| Hybrid 0.7 / 0.3 | Semantic | 6 | 9 |
| Hybrid 0.5 / 0.5 | Fixed-size | 6 | 10 |
| Hybrid 0.5 / 0.5 | Structure-aware | 7 | 8 |
| Hybrid 0.5 / 0.5 | Semantic | 6 | 9 |

Dense search and hybrid 0.7 / 0.3 give the same 20 chunks, so reranking them should end with the same top 5.

#### Procedure
1. Take the 20 candidates.
2. Give the reranker the question and each chunk with its heading path, the same text both indexes use.
3. Sort by reranker score and keep 5, showing each chunk's position before and after.
4. Build the reranker as a replaceable part, so another model can be swapped in.
5. Report results before and after reranking, and the score for the question that has no answer.
6. Test with a fake reranker, so tests need no download or payment.

#### Reranker options
| Option | What it adds | Watch out for |
|---|---|---|
| Local cross-encoder: `ms-marco-MiniLM-L-6-v2` with `fastembed` | Free per question, reranking runs on your computer, one download of about 80 MB (Apache 2.0) | Trained on web search results, not code documentation. Adds 3 packages and moves `huggingface_hub` from 2.5.0 to 1.33.0 |
| Hosted reranker through OpenRouter, such as Cohere | Existing API key, no model download | Sends chunk text to one more company (embedding already sends it through OpenRouter). Costs money per question |
| LLM as judge | No separate reranking model | Needs the answer-writing model, which is not chosen yet. Slower per question |

**Hosted cost for a full test report** (about 99 rerankings): roughly 0.01 US dollars with `cohere/rerank-5-fast`, priced per token, or about 0.20 with `cohere/rerank-v3.5`, priced per request. Prices are from OpenRouter's list on 1 December 2026.

#### Tools
The chosen reranker, and `pytest`. A local model would be saved in `data/models`, which Git ignores.

#### Not in this step
Writing answers, citations and confidence scoring.

#### Done when
A question returns 5 reranked chunks with scores, the test report compares before and after, and the tests pass.

#### Decisions to make
1. **Reranker:** choose one of the three options. Suggested: the local cross-encoder, because it is free and adds no further sharing of document text. Searching by meaning still needs the embedding service.
2. **Suggested change A:** compare reranking dense search, hybrid 0.7 / 0.3 and hybrid 0.5 / 0.5, to inform the choice of weights.
3. **Suggested change B:** a `--rerank` option showing positions before and after, reranked columns in the test report, and the top score for the unanswerable question.

#### Changes noted
- **Reranker:** hosted `cohere/rerank-5-fast` through OpenRouter, chosen because it is easier to deploy. Part A had suggested the local model. No new library was installed.
- **A and B (accepted).** Run `python -m hybrid_rag.evaluation --rerank`, or add `--rerank` to a search.
- To save calls, the report scores each chunk once per question and re-uses the score for the three candidate lists. A chunk's score was checked to be the same alone or among others.
- **Measured:** reranking a structure-aware search costs about 0.06 US dollars per 1,000 questions, the full report with reranking about 0.003, and a call took 0.7 seconds on average.
- **Results:** reranked dense and hybrid 0.7 / 0.3 candidates put the answer in the top 5 for 10 (fixed-size), 10 (structure-aware) and 8 (semantic) of 10 questions. With hybrid 0.5 / 0.5 the top 5 count fell from 10 to 8 for structure-aware, because two answers were no longer candidates, and was unchanged for the other two strategies. The weights and test questions are unchanged.
- **Unanswerable question:** its best score was 0.256, while the lowest best score among the answered questions was 0.485 (dense candidates). This rests on one question, so no cut-off is chosen.
- **One answer fell:** with semantic chunks, the error message answer moved from 4th to 9th. The reranker put the chunk naming the error first, but the fix is in the next chunk, the split found in Step 6.

### Part B: After building (interview questions)

1. **Scenario:** OpenRouter is unavailable for an hour. Which searches still work, and what happens when someone asks for reranked results?
2. **Scenario:** A teammate suggests skipping the first search and sending all 251 chunks to the reranker for every question. What would you gain, and what would it cost?
3. **Normal:** How does a cross-encoder compare a question with a chunk differently from dense search?

Status: not answered yet.
