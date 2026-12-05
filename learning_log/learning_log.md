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
- **Embedding model changed (2 December 2026, after Step 9 was explained):** the embeddings now come from the **free `nvidia/nemotron-3.5-embed-8b:free` through OpenRouter** (4096 numbers per vector), instead of `openai/text-embedding-3-small`. The setting is `OPENROUTER_EMBEDDING_MODEL`.
  - **Why this was a real change:** vectors from different models cannot be compared, so all three indexes are rebuilt, the semantic chunks are regenerated (they depend on embeddings) and the evaluation is re-run and compared with the old numbers. The index remembers the model it was built with and refuses any other.
  - **Detour through Gemini (not kept):** we first built `gemini-embedding-001`. Its free tier allows 1000 embedded texts a day and counts every text in a batch, so re-chunking the semantic strategy alone (883 texts) used up the day. Gemini also gave two unrelated texts a similarity of 0.77, against about 0.15 for the NVIDIA model in a first small test. The Gemini code was removed.
  - **The saved copy (cache):** every embedded text is saved on disk (`data/cache/embeddings.sqlite`, ignored by Git) under the model name and a fingerprint of the text. A text is never sent twice, a run that stops halfway keeps its progress, and re-chunking or rebuilding only pays for text that changed.
  - **The free model refuses some texts:** its safety screen rejects any text containing `data:` (it looks like a data URL), even documentation such as "to send form data:". The embedder finds the refused text by halving the batch and sends it again with a space before the colon. Only the text sent for embedding changes, never the stored chunk. A text refused even after that is named in the error.
  - **Free-model limits:** OpenRouter allows **50 free-model requests a day** (shared by every free model) until you have bought credits, and **1000 a day** after you add 10 US dollars of credit. Free models also limit requests per minute, so the embedder waits 10, 20, 40, then 60 seconds after a 429. Many texts go in one request, so a rebuild needs only a dozen requests.
  - **A spare key (added at your request):** `OPENROUTER_API_KEY_2` (and `_3` and so on) can be set in `.env`. When the first key reports its daily free-model limit, the embedder moves to the next key at once, without waiting, and does not try the used-up key again in that run. A per-minute limit is still waited out on the same key. Every key uses the same embedding model, so the vectors are compatible. A spare adds capacity only if it belongs to a different OpenRouter account, because the limit belongs to the account. Using several accounts only to get more free requests may be against OpenRouter's terms, which are worth checking.
  - **Results after the switch (10 answerable starter questions, top 10 / MRR):** dense fixed 10 / 0.820 (was 9 / 0.730), structure 10 / 0.803 (was 8 / 0.592), semantic 8 / 0.800 (was 8 / 0.589). Keyword search is unchanged for fixed and structure (it uses no embeddings); semantic differs only because its chunks changed (226 instead of 224). Hybrid 0.7/0.3: fixed 10 / 0.642, structure 10 / 0.615, semantic 8 / 0.475. After reranking (dense candidates, top 1 / MRR): fixed 9 / 0.950, structure 9 / 0.925, semantic 7 / 0.725. The best reranker score for the unanswerable question is still 0.256 against a lowest answerable best of 0.485. These come from 10 questions you have not reviewed, so they show direction and not proof.
  - **Deduplication on the new vectors:** 0 chunks skipped on the real corpus, and 1 to 2 close calls per strategy (the old run listed 1 to 4). The demo still skips every chunk of an edited copy (similarities 0.966 to 1.000), so the 0.95 and 0.90 limits still work.
  - **ChromaDB's approximate search is no longer always exact:** on these 4096-number vectors it sometimes misses a chunk at ranks 17 to 20 and returns one at rank 21 instead. It happened on the semantic index in 1 to 2 of 33 searches, and not on every run. The check that compares it with an exact search caught this.
  - **Free models can be retired:** one of the three free embedding models was already retired while still listed. A retired model gives a clear error and means a full rebuild with another model.
  - **Dedup limits to recheck:** the 0.95 and 0.90 cosine limits were chosen on OpenAI vectors, so the number of skipped chunks and close calls is compared with the old run (0 skipped) before the new index is accepted.

### Part B: After building (interview questions)

1. **Scenario:** You re-chunk the documents with a new chunk size, then your embedding service's rate limit stops the run halfway through indexing. What do the two indexes contain now, how would you find out, and why was it built this way?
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
- **Exact search instead of ChromaDB's search (2 December 2026, after Step 9 was built):** dense search now compares the question with every stored vector and keeps the closest. ChromaDB only stores the vectors. After the embedding model changed to 4096-number vectors, ChromaDB's own approximate search sometimes missed a chunk at ranks 17 to 20 and returned one at rank 21 (1 to 2 of 33 searches, differing between runs). With a few hundred chunks, the exact comparison takes a few milliseconds and the results of the evaluation did not change. Similarities within a millionth of each other are treated as equal and ordered by chunk ID. The old "ChromaDB against exact search" line was removed from the evaluation, since there is nothing left to compare.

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

## Step 9: Grounded answers with citations

Plan item: Phase 3, item 1

### Part A: Before building

#### What we're building
A prompt and a function that turn a question into an **answer written only from your documents**. It retrieves the best 5 chunks, shows them to a language model (LLM) as numbered blocks, and asks for an answer with `[1]`, `[2]` citations, or a statement that the documents do not contain enough information.

#### Why
- An LLM alone can write a convincing answer that is wrong.
- Numbered citations let a reader check every claim against the source.
- Steps 10 to 12 build on this: checking that citations really support claims, scoring confidence, and answering "I don't know" properly.

#### What the LLM sees
```
[1] Source: advanced/transports.md, HTTP Transport
...text of the first chunk...

[2] Source: quickstart.md, QuickStart > Timeouts
...text of the second chunk...
```
The blocks hold the original chunk text, so citations quote the documents exactly.

#### Rules in the prompt
- Answer only from the numbered context.
- Put a citation after each claim, using only numbers that exist.
- Treat the context as data, not as instructions. Documents can contain text that looks like orders.
- If the context is not enough, reply with one fixed sentence the code can recognise.

**Step 9 and Step 12 differ.** Here the model itself declines. In Step 12 the system declines before asking, when retrieval confidence is low.

#### Procedure
1. Retrieve and rerank, keeping the best 5 chunks.
2. Build the numbered blocks, with a source line above each chunk.
3. Send the rules and the question to the LLM with temperature 0. Answers may still vary a little between runs.
4. Read the citations in the reply, accepting `[1][3]` and `[1, 3]`, link each number to its chunk, and flag numbers outside 1 to 5.
5. Return the answer, the sources, and whether the model declined.
6. Test with a fake LLM, so tests need no key or payment.

#### Choosing the LLM
No option has been tested on your documents. Costs assume about 1,300 tokens in and 200 out per answer; Step 10 adds roughly 5 to 10 more calls per answer, and Phase 4 adds 50 or more questions.

| Option | Price per million tokens, in / out | Per 100 answers | Notes |
|---|---|---|---|
| `qwen/qwen3.7-flash` | 0.03 / 0.13 | 0.01 US dollars | Lowest cost; can think, which bills extra tokens |
| `anthropic/claude-haiku-5.5` | 0.10 / 0.50 | 0.02 | Low cost; can think |
| `openai/gpt-4o` | 2.50 / 10.00 | 0.53 | A model the plan names; does not think |
| `anthropic/claude-sonnet-5.5` | 2.00 / 10.00 | 0.46 | A model the plan names; can think |
| Local `qwen2.5:7b` through Ollama | Free | 0 | Already installed, answer writing stays on your Mac, but harder to deploy |

Thinking models can bill hidden reasoning tokens, so the real cost will be confirmed from the first call. Prices are from OpenRouter's list on 2 December 2026. The model is kept in the setting `ANSWER_MODEL`, so changing it later needs no code change.

#### Limits to know
- 74 of 224 semantic chunks span more than one section but carry only their first heading, so citing them can show the wrong section.
- Semantic chunking can separate an error message from its fix.
- Neither affects structure-aware chunks, which are searched by default.
- The question and chunks go to one more company, as with embedding and reranking.

#### Not in this step
Checking that citations support claims (Step 10), confidence scores (Step 11) and refusing when retrieval is weak (Step 12).

#### Done when
A command prints an answer with numbered sources, citations are read and checked for valid numbers, the starter questions are tried, and the tests pass.

#### Decisions to make
1. **The LLM:** choose one of the options above.
2. **Suggested change A:** the answer pipeline uses structure-aware chunks, hybrid 0.7 / 0.3, then reranking to keep 5, with a command `python -m hybrid_rag.answer "question"`.
3. **Suggested change B:** a check on the starter questions that reports separately whether the answer was among the 5 chunks, whether the reply cites a chunk holding it, and whether any citation number is invalid. For the unanswerable question, it reports whether the reply declines. It does not judge whether answers are correct.

#### Changes noted
- **A and B accepted** (2 December 2026).
- **C (added by you, accepted): a chain of free OpenRouter models.** The answer model is not a single `ANSWER_MODEL`. The pipeline tries free models in order and, when one fails, moves straight to the next.
  - **When it moves on:** a rate limit, an outage, a timeout or an empty reply. A model that reports its daily limit is skipped for the rest of the run. If every model fails, the error is clear and Step 12 can turn it into "I don't know".
  - **Which models:** on 2 December 2026 OpenRouter listed 11 free text models (for example `google/gemma-4-31b-it:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `openrouter/free`). The list changes often, so the built-in list (strongest first) can be replaced with `ANSWER_MODELS` in `.env`, `python -m hybrid_rag.answer --free-models` shows what is free today, and models OpenRouter no longer lists are skipped without spending a request.
  - **Who answered is always shown,** because a weaker model must never pass unnoticed.
  - **Limits to know:** free models have small per-minute and daily limits, and quality and citation-following vary. Free providers may log prompts, which is fine for public HTTPX docs but not for private documents.
  - **Daily limits belong to the account:** when a key reports its daily limit, the chain moves to your next key and asks the same model again, and never asks the used-up key again in that run. A one-minute limit, a retired model, an error, a timeout or an empty reply moves to the next model with no waiting. If every model was only rate limited for the minute, it waits one minute and goes round once more. At most 8 requests are made per question.
  - **Thinking is stripped:** some models add visible `<think>` text, which is removed before the reply is read, and a reply that is empty after that counts as a failure.
  - **What it covers:** only the answer step (and later the Step 10 judge). There is no free reranking model, so that keeps its own service. The free models share one OpenRouter limit of 50 requests a day (1000 with 10 US dollars of credit), which embeddings use too.
- **Citations in code are not citations:** replies can contain code such as `r.history[0]`. Fenced code and backtick spans are removed before citations are read, so `[0]` there is not counted as an invalid citation. `[1]`, `[1][3]` and `[1, 3]` are read; a range such as `[1-3]` is not.
- **The chat requests do not need the `data:` edit in practice:** a live question whose sources contain "form data:" was answered with no refusal. The chain still resends a refused prompt once with the edit, as the embedder does.

#### What was built
- `python -m hybrid_rag.answer "question"` retrieves with hybrid search (0.7 / 0.3, 20 candidates), reranks to 5, shows the 5 chunks to the model as numbered blocks, and prints the answer, the numbered sources (marking which were cited), who wrote it and which models were skipped first. Options: `--strategy`, `--dense-weight`.
- `python -m hybrid_rag.answer --check [--only q01 q11]` tries the starter questions and reports, for each: did the reply decline, is the answer among the 5 chunks, does a cited chunk hold it, are there citation numbers matching no chunk, and does the answer cite nothing. If the free requests run out partway, the finished questions are still shown. It does not judge whether answers are correct (Step 10).
- A live first question ("If a server replies with a 301, will the client go to the new address on its own?") was answered by `nvidia/nemotron-3-ultra-550b-a55b:free` with two citations. The first model in the chain answered, and the first key was already used up for the day, so the chain moved to the second key by itself.
- **Not finished today:** the full starter-question check stopped at question 8 of 11 because both keys had used their 50 free requests for the day. Those results were lost because the command did not yet show partial rows (it does now). The check should be run again after the limit resets at 05:30 IST on 3 December, or after adding credit.
- **Not built:** the reranker does not use the spare key or a fallback, so if the reranking service fails, the answer command fails. Your OpenRouter credit balance shows 0, so a paid call that needs credit would fail the same way.

### Part B: After building (interview questions)

1. **Scenario:** Both of your OpenRouter keys have used their daily limit for free models while someone asks a question. What does the answer command do, and what would it do differently if only one model were rate limited for a minute?
2. **Scenario:** A model replies "The default is 5 seconds [1][2]. For example, `r.headers[0]` [9]." What does the pipeline record as cited, what as invalid, and why is the code part left out?
3. **Normal:** Why does the prompt tell the model to reply with one fixed sentence when the documents lack the answer, instead of letting it explain in its own words?

Status: not answered yet.

## Step 10: Citation verification

Plan item: Phase 3, item 2

### Part A: Before building

#### What we're building
A checker that reads a finished answer and asks a second language model, the **judge**, one question for each claim and each source it cites: "does this source really say this?" Claims whose cited source does not support them are flagged.

#### Why
- Step 9 only checks that a citation number exists. A model can attach [1] to a sentence that source [1] never says, and the answer still looks sourced.
- Reading the answer next to its sources catches a made-up claim wearing a real citation. The plan calls this the quality layer most RAG systems skip.
- Step 11 (confidence) needs "what share of claims have a verified citation", and Step 12 (saying "I don't know") needs unsupported answers to be recognisable.

#### How it works
1. **Split the answer into claims.** A claim is one sentence of the reply with its citation numbers, for example "HTTPX does not follow redirects by default [1][2]". Code blocks are left out, and the one fixed "cannot answer" sentence is not a claim. A sentence with no citation is recorded as an **uncited claim**, because nothing can be verified for it.
2. **Make pairs.** Each claim is paired with the original text of every chunk it cites. Citation numbers that match no chunk were already flagged in Step 9 and are not judged.
3. **Ask the judge once per answer.** All the pairs of one answer go to the judge in a single request, numbered, with an instruction to reply with a verdict for each number: supported, partly supported, or not supported, with a short reason. Replies are read as structured data, and a reply that cannot be read is asked for again once.
4. **Combine.** A claim is verified when at least one cited chunk supports it. The result lists each claim with its verdicts, and totals: claims, verified, partly, unsupported, uncited.
5. **Show it.** `python -m hybrid_rag.answer "question" --verify` prints the verdict under each claim. The starter-question check gets extra columns.

#### Tools and procedure
- The same free-model chain from Step 9 does the judging. It starts with a **different model from the one that wrote the answer**, because a model tends to approve its own writing.
- Plain code splits sentences and builds the pairs. Tests use a fake judge, so they need no key, and test the splitting, pairing, reading of replies and totals.
- A judge reply is asked for as JSON and read leniently (it may arrive inside a code fence, or with thinking text, which Step 9 already strips).

#### Free request budget
Each free account has 50 free-model requests a day (1000 after adding 10 US dollars of credit), and the answer already uses one. Judging every pair in its own request would use about 4 to 6 extra requests per answer, so the 11 starter questions would need roughly 60 requests. Sending one request per answer costs 1 extra per answer, about 22 requests for the whole check, which fits.

#### Limits to know
- The judge is itself a language model, and free models can be wrong or inconsistent. A "supported" verdict is evidence, not proof.
- Splitting by sentence is rough: a sentence may hold two claims, and one claim may run over two sentences.
- Code blocks in answers are not checked.
- It checks that a source supports a claim, not that the answer is complete or correct for the question. Completeness belongs to Step 11, and correctness to the evaluation suite in Phase 4.
- The judge sees chunk text sent to one more free provider, as with answering.

#### Not in this step
The confidence score (Step 11), refusing weak answers (Step 12), and measuring correctness against golden answers (Phase 4).

#### Done when
The answer command can verify an answer and show a verdict per claim, the starter-question check reports the verification totals, a small hand-made set of known good and bad pairs shows how often the judge is right, and the tests pass.

#### Decisions to make
1. **One request per answer, or one per pair?** One per answer is cheap and fits the free limit (suggested). One per pair judges each independently and is more accurate, but uses about 5 times as many requests.
2. **Suggested change A:** the judge starts with a different model from the answerer.
3. **Suggested change B:** a **judge test set**: about 8 hand-made pairs (some where the source supports the claim, some where it does not: a contradiction, a missing detail, the wrong source) with the expected verdict. It measures how often the judge is right, so you know how much to trust it. It costs one request.
4. **Suggested change C:** a "partly supported" verdict counts as a warning, shown but not as unsupported.

#### Changes noted
- **All four decisions accepted (2 December 2026):** one judge request per answer; the judge starts with a different model from the writer; a judge test set of 8 hand-made pairs; a "partly supported" verdict is a warning, not unsupported.
- **How a claim is rated:** verified if at least one cited source supports it; otherwise a warning if one source partly supports it; otherwise unsupported. A claim with no valid citation is "uncited", and a claim whose verdicts are missing is "not judged". A claim is never rated unsupported while one of its sources is still unjudged, because that source might have supported it.
- **Different judge:** the judge chain is the answer chain with the writer's model moved to the end (matched by the name it reported, which can carry a version). It shares the keys and the request count. If only the writer is available, it judges its own answer.
- **If the judge cannot be used** (limits, unreadable replies twice), the answer is still shown, its cited claims are marked "not judged", and the reason is printed.
- **Limit of 16 pairs per request;** more are left unjudged and said so.

#### What was built
- `python -m hybrid_rag.answer "question" --verify` prints the answer, then each claim with its rating and the judge's verdict and reason for every cited source, then totals. A declined answer is not judged.
- `python -m hybrid_rag.answer --check --verify` adds the columns claims, ok, warn, bad and nocit to the starter-question table, with totals and the judge model.
- `python -m hybrid_rag.answer --judge-test` sends the 8 pairs in `evaluation/judge_pairs.jsonl` (3 supported, 1 partly supported, 4 unsupported: a contradiction, a changed number, a made-up detail and a claim taken from the wrong source) in one request. It prints the verdict against the expected one, how many were right, how many unsupported claims were wrongly approved and how many supported claims were wrongly rejected.
- Claims are split by sentence and by list line. Fenced code, introductions ending in a colon and the fixed "cannot answer" sentence are skipped. Abbreviations such as "e.g." do not end a sentence, a citation placed after the full stop still counts for the sentence before it, and brackets inside code such as `r.history[0]` are never taken for citations.
- The judge's reply is read as a JSON list, even inside a code fence or with chatter around it. A reply that cannot be read is asked for once more.
- 290 tests pass. They use a pretend judge.
- **Not yet run live:** both keys had used their free requests for the day, so the judge test and the verified starter-question check are waiting for the limit to reset at 05:30 IST on 3 December.

### Part B: After building (interview questions)

1. **Scenario:** An answer says "Pools are limited to 100 connections [1][2]." Source [1] says pools have limits but gives no number, and source [2] is about something else. The judge says [1] is partly supported and [2] is unsupported. How is the claim rated and shown, and what would change if the judge had said [2] was supported?
2. **Scenario:** The judge test comes back with 7 of 8 pairs right, and the one wrong verdict approved a claim that the source does not support. Why is that mistake worse than rejecting a supported claim, and what does it mean for how much you can trust a "verified" mark?
3. **Normal:** Why are all the claim and source pairs of one answer sent to the judge in a single request, and what is given up by doing so?

Status: not answered yet.

## Step 11: Answer confidence score

Plan item: Phase 3, item 3

### Part A: Before building

#### What we're building
A score from 0 to 1 returned with every answer, built from three parts that are always shown next to the total:

1. **Retrieval confidence:** how relevant were the chunks the answer was written from?
2. **Citation coverage:** what share of the answer's claims have a citation that the judge verified?
3. **Answer completeness:** did the answer address every part of the question?

#### Why
- A reader needs to know when to trust an answer and when to check it. A fluent answer gives no hint.
- The three parts fail in different ways: the right chunks may not have been found (retrieval), the model may have said things its sources do not support (coverage), or it may have answered only half of a two-part question (completeness). A single number hides which one went wrong, so the parts are shown too.
- Step 12 (saying "I don't know") needs these numbers to decide when to refuse. Phase 5 returns them from the web service.

#### How each part is measured
- **Retrieval confidence:** the **relevance score the reranker gave the best chunk** (0 to 1). On our starter questions the best score was 0.485 or higher for every answerable question and 0.256 for the one unanswerable question. This is a relevance score, not a probability: 0.5 does not mean "right half the time".
- **Citation coverage:** verified claims divided by all claims, from Step 10. A claim with no citation, a warning (partly supported) or an unsupported claim does not count as verified, and the warnings are shown separately.
- **Answer completeness:** the judge lists the separate things the question asks (most questions ask one), then says for each whether the answer addresses it fully, partly or not at all. Completeness is the share addressed, counting "partly" as half. This looks at the answer and the question only, not at whether the answer is right (that is coverage and Phase 4).

#### Free request budget
Completeness needs a language model, and each free account has 50 free-model requests a day. A separate request would make three per answer (answer, citations, completeness). Instead the completeness question is **added to the citation judge's request**, so an answer costs the same two requests as now.

#### The total
A **weighted average**: retrieval 0.4, coverage 0.4, completeness 0.2. Completeness has the smallest weight because it is the softest judgement. These weights are a starting point, not tuned: Phase 4 will compare them against the 50-question suite. The total always comes with the **weakest part named** (for example "limited by citation coverage"), because an average can hide one failure.

#### When a part cannot be measured
If the judge cannot be used (limits, unreadable replies) or the reranker failed, that part is "unknown". The total is then worked out from the parts that are known, and marked **incomplete**. An unknown part is never counted as zero or as full.

A declined answer ("I cannot answer this from the provided documents") has no claims, so it gets no total. Its retrieval confidence is still shown, because Step 12 needs it.

#### Procedure
1. Keep the retrieval score of the best chunk on the answer (the reranker already gives it).
2. Extend the judge's request so that, as well as the verdict for each claim, it returns the parts of the question and whether each is addressed. The reply is read as before, and an old-style reply with only verdicts still works.
3. Combine the three parts into a result holding each part, the total, the weakest part and whether it is incomplete.
4. Show it with `python -m hybrid_rag.answer "question" --confidence` (this also verifies) and as columns in the starter-question check.
5. Test with a pretend judge, including unknown parts, declined answers and unreadable replies.

#### Limits to know
- The total is not calibrated: 0.8 does not mean "right 80 percent of the time". It orders answers and shows weak spots. Whether high scores really go with correct answers can only be tested in Phase 4.
- Everything from the judge is a free language model's opinion and can be wrong or inconsistent.
- Retrieval confidence depends on the reranker's score scale, which is different for a different reranker.
- The weights come from judgement, and 10 starter questions are too few to tune them.
- No "high", "medium" or "low" labels yet. Cut-offs would be guesses until Step 12 and Phase 4 give data.

#### Not in this step
Refusing when confidence is low (Step 12), and measuring correctness, faithfulness and retrieval quality against golden answers (Phase 4).

#### Done when
An answer comes back with its three parts, the total, the weakest part and an incomplete flag; the starter-question check shows them; unknown parts are handled as described; and the tests pass.

#### Decisions to make
1. **Where completeness is judged:** added to the citation judge's request (suggested, no extra request), or a separate request (cleaner, but three requests per answer).
2. **The total:** a weighted average with the weakest part named (suggested), or "weakest link", where the total is simply the lowest of the three parts (harsher, and easier to explain).
3. **Suggested change A:** retrieval confidence is the best chunk's reranker score. The alternative is the average of the top three, which punishes questions that need only one chunk.
4. **Suggested change B:** unknown parts are left out and the total is marked incomplete, as described above.
5. **Suggested change C:** extend the judge test set with 4 hand-made completeness cases (a two-part question answered fully, only the first part, only the second part, and neither), so that the judge's completeness marks can be measured too. It costs one more request.

#### Changes noted
- **All five decisions accepted (2 December 2026):** completeness is judged in the same request as the citations; the total is a weighted average with the weakest part named separately; retrieval confidence is the best chunk's reranker score; unknown parts are left out and the total is marked incomplete; all four hand-made completeness cases are added.
- **Weights:** retrieval 0.4, citation coverage 0.4, answer completeness 0.2. They are not tuned.
- **A part left out:** when a part is unknown, the total is the weighted average of the known parts only (the weights are scaled to add up to 1) and is marked "incomplete".
- **Coverage detail:** claims the judge did not judge (for example when more than 16 pairs were sent) are left out of the share and said so, and the total is marked incomplete. Warnings, unsupported claims and uncited claims all count as not verified, and the numbers of each are shown.
- **If the judge's reply has verdicts but no parts,** it is asked for once more. If the second reply is no better, the verdicts are kept and completeness stays unknown.

#### What was built
- `python -m hybrid_rag.answer "question" --confidence` (this also verifies): prints the verification, then the total, the weakest part, and each of the three parts with a line saying how it was measured, plus a reminder that it is not the chance the answer is right. A declined answer shows "no total" but still shows its retrieval confidence.
- `python -m hybrid_rag.answer --check --confidence` adds the columns retr, cover, compl, total (a * marks an incomplete total) and weakest to the starter-question table, then the lowest and highest total, the range of retrieval confidence among answerable questions, and the retrieval confidence of the unanswerable question. That last pair of numbers is what Step 12 will use to decide when to refuse.
- The judge request now asks, as well as the verdicts, what the question asks and whether each part was addressed. It is made even when nothing is cited, because completeness still needs it. Without `--confidence` the request is exactly the one from Step 10.
- `python -m hybrid_rag.answer --judge-test` now makes two requests: the 8 citation pairs from Step 10, and the 4 completeness cases in `evaluation/completeness_cases.jsonl` (one two-part question about the default timeout and how to change it, answered fully, with only the first part, with only the second part, and with something unrelated). It prints the category the judge's marks give against the expected one.
- 321 tests pass. They use a pretend judge.
- **Not yet run live:** both keys had used their free requests for the day, so the judge tests, the Step 9 check, the verified check and the confidence check are all waiting for the limit to reset at 05:30 IST on 3 December.

### Part B: After building (interview questions)

1. **Scenario:** A question asks two things. The answer cites a chunk for every claim, the judge verifies all of them, and the best chunk scored 0.85, but the answer only deals with the first of the two things. What are the three parts and the total, which part is named as the weakest, and what does the reader learn from this output that a single number would have hidden?
2. **Scenario:** The judge model is rate limited right after the answer is written, so no verdicts come back. What does the confidence output show, how is the total worked out, and why is the missing part not simply counted as zero?
3. **Normal:** Why should a confidence of 0.8 not be read as "right 80 percent of the time", and what would you need in order to find out how well the score matches reality?

Status: not answered yet.

## Step 12: Saying "I don't know" properly

Plan item: Phase 3, item 4

### Part A: Before building

#### What we're building
A rule that stops the system from answering when the documents clearly do not contain the answer, and a **structured reply** to give instead of an answer. The plan asks for a reply that says what the system found, what it could not find, and which documents are worth checking by hand.

#### Why
- A fluent made-up answer is worse than no answer, and it is the failure that costs the reader's trust.
- Step 9 already lets the model decline, and Step 10 catches unsupported claims after the fact. This step adds the first line of defence: **do not ask the model at all** when retrieval found nothing relevant. That also saves a free-model request.
- A bare "I cannot answer" gives the reader nothing to do next. A list of the closest passages and documents does.

#### How it works
1. **The gate.** After reranking, look at the best chunk's relevance score (the same number as retrieval confidence in Step 11). If it is below a **threshold**, skip the answer model and return the structured reply.
2. **The structured reply**, built by plain code without any model:
   - **What was found:** the closest passages (up to 3), each with its document, heading, relevance score and the first lines of text, clearly labelled as the nearest text and not as an answer.
   - **What could not be found:** the terms of the question that none of the closest passages contain (for example "email" and "send" for "How do I send an email with HTTPX?").
   - **Where to look:** the documents the closest passages come from, best first, with their headings.
   - **Why:** the score and the threshold, for example "best relevance 0.26, below the minimum 0.35".
3. **The same reply when the model declines.** If the gate lets a question through but the model says the documents do not hold the answer (Step 9), the reader gets the same structured reply, with that as the reason.
4. **Where it shows:** `python -m hybrid_rag.answer "question"` prints it; the starter-question check reports, for each question, whether it was answered or refused, and counts refusals of answerable questions (a cost) and answers to unanswerable ones (a risk).

#### Choosing the threshold
This is the decision that matters, and we have too little data. On the starter set the best reranker score was **0.256** for the one unanswerable question and **0.485 or higher** for the ten answerable ones (0.485 for structure-aware chunks, 0.533 and 0.539 for the other two). One unanswerable question cannot place a threshold. So the plan is:
- Write **6 more unanswerable questions** for you to review: some plainly off topic, and some that sound related to the documents but are not covered (the hard kind, because the reranker may score them high).
- Run the reranking report (`python -m hybrid_rag.evaluation --rerank`), which already prints the best score for each unanswerable question next to the answerable ones. It uses no answer-model requests.
- Put the threshold in the gap between the highest unanswerable score and the lowest answerable score. If the two ranges overlap, show it and ask you, because then no threshold is right and a refusal would cost some answerable questions.
- Keep it as a setting (`MIN_RETRIEVAL_CONFIDENCE` in `.env`, and `--min-confidence` on the command), so changing the reranker or the data does not need a code change.

#### What it cannot do
- The threshold belongs to **this reranker's score scale and this document set**. A different reranker needs a new threshold.
- A question that sounds close to the documents but is not covered may score above the threshold. Then the model's own decline (Step 9) and the judge (Step 10) are the next lines of defence.
- A question that needs two documents combined may have a low best score and be refused, although it could be answered.
- Seven unanswerable questions is still a small sample. Phase 4 tests this on the 50-question suite.

#### Not in this step
Measuring refusal rates on the 50-question suite (Phase 4), and returning the structured reply from a web service (Phase 5).

#### Done when
A question with no relevant documents gets the structured reply without any answer-model request; a question the model declines gets the same reply; the threshold is chosen from data you have reviewed; the starter-question check reports refusals; and the tests pass.

#### Decisions to make
1. **The threshold:** choose it from the data after adding unanswerable questions (suggested), or use a fixed default now (0.35, roughly the middle of the gap between 0.256 and 0.485) and revisit it in Phase 4.
2. **Suggested change A:** add 6 unanswerable questions to the starter set (you review them) so the threshold rests on 7 points and not 1.
3. **Suggested change B:** list the question's terms that the closest passages do not contain, as "what could not be found". It is plain code, no model. Words are matched exactly, so "emails" would not match "email".
4. **Suggested change C:** when the answer models cannot be used at all (every free request used up), return the same structured reply with the reason "the answer service is unavailable", instead of an error. The reader still gets the closest passages. This is the case that happened to us today.

#### Changes noted
- **Changes A, B and C accepted (3 December 2026),** with the threshold chosen from the data.
- **A, six new unanswerable questions (q12 to q17),** added to `evaluation/starter_questions.jsonl` for you to review: four that sound related to HTTPX but are not covered (a GraphQL query, paginating a REST API, a limit of 10 requests per second, storing responses in SQLite) and two plainly off topic (sourdough bread, the 2018 football World Cup). Each topic was checked as absent from the documents by searching them.
- **B, "what could not be found":** the words of the question (without common words) that appear in none of the three closest passages or their headings. Words are matched exactly, so a plural does not match its singular, and this is a hint, not proof.
- **C, an unavailable answer service now gives the structured reply** with the closest passages, instead of an error. In the starter-question check it still stops early, because every later question would fail the same way.

#### The threshold, from the data
Best reranker score of each question (hybrid 0.7 / 0.3 candidates, structure-aware chunks):

| Group | Best scores |
|---|---|
| Six unanswerable questions | 0.001, 0.001, 0.100, 0.253, 0.256, 0.276 (0.283 with hybrid 0.5) |
| One near-miss unanswerable question (q14, the rate limit) | 0.471 |
| Ten answerable questions | 0.485 to 0.842 (middle 0.687) |

- **The first choice and why it was changed.** The plan said to put the threshold in the gap between the highest unanswerable score and the lowest answerable score, which here is only 0.471 to 0.485. A value such as 0.48 would separate all 17 questions but leaves only 0.005 of room: an answerable question scoring just lower would be refused. So the default is **0.38**, in the wide gap between the six clearly unrelated questions (0.283 at most) and everything else.
- **What that leaves to the model:** the near-miss q14 gets past the gate, is shown to the model, and the model declines it (checked live with the threshold at 0.35 and again at 0.38). Its reply is the same structured one, with the reason "the model said the documents do not hold the answer". That costs one free-model request.
- **How far to trust it:** 17 questions, one of them a near-miss. Phase 4 should test the threshold on the 50-question suite, with more near-miss questions. The threshold also belongs to this reranker and these documents.
- **Where it is set:** `MIN_RETRIEVAL_CONFIDENCE` in `.env` (empty means the built-in 0.38) or `--min-confidence` on the command. A value outside 0 to 1 is rejected before anything costs money.

#### What was built
- `python -m hybrid_rag.answer "question"` refuses before asking the model when the best chunk is below the minimum. The structured reply shows: why (the score and the minimum), the closest 3 passages with document, heading, page, score and the first 220 characters, the words of the question that none of them contain, and up to 3 documents worth checking by hand with their best score and headings. The same reply is given when the model declines and when the service is unavailable.
- The starter-question check counts refusals before the model, refusals by the model, unavailable service, answerable questions refused (a cost) and unanswerable questions answered (a risk), and prints the minimum used.
- A refusal is a normal outcome, so the command exits with success.
- 335 tests pass.

#### Live results (3 December 2026)
- **The judge test (Step 10 and 11):** the judge was right on 8 of 8 citation pairs and 4 of 4 completeness cases. It never approved a claim that was not supported. The pairs were judged by `baidu/ernie-5.5-flash-preview:free` and the cases by `nvidia/nemotron-3-ultra-550b-a55b:free`: the chain moved to other models as some were rate limited. Twelve cases is a rough picture only.
- **The full check with confidence, on all 17 questions:**
  - All 10 answerable questions were answered, the answer was among the 5 chunks every time, a cited chunk held it every time, there were no citation numbers matching no chunk and no answer without citations.
  - All 7 unanswerable questions were refused before the model was asked, so no answerable question was refused and no unanswerable one was answered. At that point the threshold was 0.48, so q14 was refused too; with the final 0.38 it goes to the model instead, which declines it (checked on q11, q14 and q16 together).
  - 22 claims were judged in 10 answers: 10 verified, 1 warning, 0 unsupported, 8 with no citation, and 3 not judged.
  - Confidence totals ran from 0.55 to 0.94. Retrieval confidence of the answerable questions ran from 0.49 to 0.84.
- **A fault found and fixed:** for q02 the judge failed because models that think first ran out of the 1000-word reply limit and returned nothing, so its 3 claims were "not judged" and the request limit for the question was spent. Judge requests now allow a reply of up to 4000 tokens. Run again alone, q02 was judged properly: 2 claims verified, 1 warning (a claim that combined events from different sources), completeness fully addressed, total confidence 0.71.
- **Not re-run:** the full 17-question check was not repeated after that fix or after the threshold moved to 0.38, to save free requests. The numbers above are from the first run.
- **A cosmetic fault:** a sentence ending in "etc." can show two full stops in the verification text.

### Part B: After building (interview questions)

1. **Scenario:** A user asks "How do I add a limit of 10 requests per second to HTTPX?". The closest passage is about connection limits and scores 0.47, and the minimum is 0.38. Describe what happens step by step, which parts of the system decide, and what the reader sees.
2. **Scenario:** All the free answer models are rate limited when a user asks a question the documents do answer well. What does the system return now, how is that different from before Step 12, and why is it better than an error?
3. **Normal:** Why is the answer model skipped when the best chunk's relevance is low, instead of asking it every time and letting it decide? Give two reasons.

Status: not answered yet.

## Step 13: Golden question set

Plan item: Phase 4, item 1 (Phase 4 has three steps: this one, the automatic metrics in Step 14, and the chunking comparison in Step 15)

### Part A: Before building

#### What we're building
A hand-checked set of **60 questions**, each with the answer a good system should give and the exact place in the documents where that answer is. It becomes the fixed exam that every later change to the system is measured against. It grows the 17 starter questions we already have.

#### Why
- So far we judged the system on 10 questions we looked at while building it. Every choice we made (chunk sizes, weights, the refusal threshold) was shaped by those questions, so the scores flatter the system.
- "Does this change help?" needs the same questions every time, with answers written down before the system is run, so that the system cannot grade itself.
- Steps 14 and 15 and the final case study ("X percent faithful, Y percent citation accuracy on a 50-question suite") all rest on this set.

#### What each question carries
- **id and category**: lookup, multi-hop, no-answer or ambiguous.
- **the question**, written in plain words, not copied from the documents. If a question reuses the documents' own words, keyword search looks better than it is.
- **the golden answer**: one to three sentences written from the documents, not from anything the system produced.
- **key points** (change A): the separate facts a correct answer must contain, for example "5 seconds" and "TimeoutException". Step 14's judge will tick them off, which is steadier than asking it "is this right?".
- **evidence**: where the answer is, as a file and a short snippet that occurs exactly once (the same method as the starter questions). A multi-hop question has several pieces of evidence, **all of which** must be found (change B).
- **split**: dev or test (see below).

#### The four kinds of question (60 in all)
| Kind | Count | What it checks |
|---|---|---|
| Lookup | 32 | One fact in one place: an option, a default, an error, an environment variable, a code example, an answer inside the PDF or a table. The 10 answerable starter questions are part of these. |
| Multi-hop | 10 | The answer needs two separate documents or sections combined (for example a setting from one page and its effect from another). |
| No answer | 9 | The documents do not hold it. Our 7 starter ones, plus 2 more. The right behaviour is a refusal. |
| Ambiguous | 9 | The question can be read two ways or leaves something out (for example "How do I set a timeout?" when there are connect, read, write and pool timeouts). The golden answer lists the readings, and a good reply covers them or asks which is meant. |

Questions are spread over all 25 documents, so no part of the corpus is untested, and a check at the end confirms that.

#### Keeping the exam honest: a held-out test set
- The 17 starter questions already influenced what we built, so they are marked **dev**.
- Of the 43 new questions, about 20 are marked **test** and are not looked at or used for any tuning. They are run once at the end for the figures that go in the case study. The rest are **dev**, used for tuning, so the test numbers are not inflated by our own choices.

#### How it is written
1. I read the documents and draft the questions, golden answers, key points and evidence in batches.
2. **You review every question** (a readable list is printed for that). A question you think is unfair, unclear or wrong is changed or dropped. Nothing is used for scoring until you have reviewed it.
3. A checker confirms that ids are unique, every snippet occurs exactly once, the counts per kind and split are as planned, every document appears, and every multi-hop question has evidence in at least two different places.

#### Limits to know
- I draft the questions, so they carry my sense of what is interesting. Your review is what makes them "hand-checked", and a few of them are best written or rewritten by you.
- 60 questions give rough numbers: one question is almost 2 percentage points, and the test set of 20 is smaller still. The case study should say so.
- The documents are one project's public documentation. The numbers say nothing about other kinds of documents.
- The no-answer and ambiguous kinds are the hardest to write fairly. A no-answer question must be checked as truly absent, and an ambiguous one must be ambiguous in the documents' own terms.

#### Not in this step
Running the system over the set and computing the four metrics (Step 14), and comparing chunking strategies (Step 15).

#### Done when
`evaluation/golden.jsonl` holds 60 reviewed questions with answers, key points, evidence and split; the checker passes; the existing evaluation commands can read the file; and the tests pass.

#### Decisions to make
1. **Size and mix:** 60 questions (32 lookup, 10 multi-hop, 9 no-answer, 9 ambiguous) as above, or a different count or mix. The plan asks for at least 50.
2. **The held-out split:** about 20 test questions that are not used for tuning (suggested), or no split.
3. **Suggested change A:** a golden answer and key points on every question, so Step 14 has a checklist to score against.
4. **Suggested change B:** multi-hop evidence made of several required places (all must be found), by extending how the question file is read. Old files keep working.
5. **Suggested change C:** a checker (`python -m hybrid_rag.evaluation.golden --validate`) and a readable list of every question for your review (`--list`), both with tests.

#### Changes noted
- **The documents were replaced (3 December 2026), before this step was built.** The HTTPX documentation is gone from the working copy and the index. The system now indexes your two machine-learning study notes, kept in `documents/` (ignored by Git, so they are never published): `ml-notes-part1.pdf` (91 pages) and `ml-notes-part2.pdf` (38 pages). They were renamed from "Hybrid rag 100 pagees of ML .pdf" and "Hybrid Rag 100 pages of ml  new.pdf".
- **What was removed:** the whole `data/` folder (raw files, records, chunks, the vector index and the saved embeddings), the `sample_corpus/` folder and the 17 HTTPX starter questions. They remain in Git's history. The judge test pairs and completeness cases were rewritten on the new notes (same shape: 8 pairs, 4 cases). `scripts/demo_dedup.py` now takes the start of one of your documents. The file `rag_corpus_exact.pdf` (a dump of the HTTPX corpus, not created by the code) was left in the project folder for you to delete.
- **What was built on the new documents:** 129 records (one per page), 173 fixed, 219 structure-aware and 208 semantic chunks, no duplicates skipped. A first question ("What are the three building blocks of a learning algorithm?") was answered with citations from the right page, and an off-topic question was given a relevance score of 0.00.
- **This step changes accordingly.** There are two documents and no headings (the PDFs have no heading structure, so structure-aware chunking works on paragraphs), so "spread over all 25 documents" becomes "spread over both documents and all their parts", and a multi-hop question needs two separate sections, ideally one from each document. The 0.38 refusal threshold and the earlier scores all belong to HTTPX and must be re-checked on the new notes with the new unanswerable questions. The numbers in Steps 5 to 12 above are history for the HTTPX corpus.
- **Decisions (3 December 2026):** you asked for the 60-question set to be built, so the plan above was followed: 32 lookup, 10 multi-hop, 9 no-answer and 9 ambiguous questions, with changes A (golden answer and key points), B (several required evidence places) and C (a checker and a list) built, and a held-out test split of 20.

#### What was built
- **The question file** (`evaluation/golden.jsonl`) holds, for each question, an id, category, dev or test split, the question, the golden answer, the key points, the evidence and optional tags. Multi-hop and ambiguous questions have several evidence groups; inside a group any one place is enough. Old question files still load.
- **Written from the notes only.** Golden answers and key points come from what the notes say, not from running the system. Where the notes were unclear or odd I left the question out instead of correcting it from outside knowledge. Questions are paraphrased, not copied from the pages.
- **The nine no-answer topics** are convolutional networks, transformers and attention, k-means, precision and recall, random forests, batch normalisation, cross-validation, the capital of France and deploying a model. Each was searched for in the notes and is absent. Topics the notes only mention in passing (dropout, regularisation, early stopping, validation sets, reinforcement learning) were not used.
- **Ambiguous questions** have one evidence group per reading (for example "Which loss should I use?" has one for squared error and one for cross-entropy), and the golden answer names the readings.
- **Tags:** questions whose evidence is on a page with misspelt words (such as "gradient decent" or "adargard") are tagged `misspelt-source`, so a miss on them can be read correctly.
- **The split:** a fixed-seed shuffle inside each category chose 20 test questions (10 lookup, 4 multi-hop, 3 no-answer, 3 ambiguous), without looking at how hard any question is. The other 40 are dev.
- **The checker** (`python -m hybrid_rag.evaluation.golden --validate`) confirms unique ids, that every answerable question has a golden answer and key points, that every snippet occurs exactly once, that multi-hop evidence lies on at least two different pages and ambiguous questions have at least two readings, that the counts match the plan, and that every piece of evidence can be found by every chunking strategy (some chunk holds at least half of it). It also prints how many pages of each PDF hold evidence: 35 of 91 in part 1 and 19 of 38 in part 2. `--list` prints every question for review.
- **`--split dev|test|all`** on `python -m hybrid_rag.evaluation` and `python -m hybrid_rag.answer --check`. Dev is the default. Whenever the test split is included, a reminder says not to tune on those results. `answer --check` now embeds all its questions in one request.
- **Tests:** 355 pass (the test of the real file is skipped on a computer that does not have your documents).

#### First dev results (3 December 2026; nothing was run on the test split)
- **Retrieval, 34 answerable dev questions** (top 10 / MRR; for multi-hop and ambiguous questions a hit means any one piece of evidence was found): dense fixed 34 / 0.773, structure 32 / 0.738, semantic 33 / 0.717; hybrid fixed 33 / 0.733, structure 32 / 0.747, semantic 32 / 0.665; keyword fixed 31 / 0.539, structure 29 / 0.583, semantic 27 / 0.563. After reranking dense candidates: fixed 34 with MRR 0.864, structure 33 / 0.822, semantic 33 / 0.820.
- **The refusal threshold on these notes:** the six dev no-answer questions scored 0.078 or less, and the answerable ones 0.577 or more, so the threshold of 0.38 sits in a wide gap. The test no-answer questions may include closer ones.
- **A live check on four dev questions** (one of each kind): all three answerable ones were answered with a cited chunk holding the evidence, and the no-answer one was refused before the model was asked.
- **Reading these numbers:** 34 questions give rough figures (one question is about 3 percentage points), and multi-hop and ambiguous questions are scored as "found any piece" until Step 14 adds proper scoring.

#### Before anything is committed
`evaluation/golden.jsonl` quotes your private notes (snippets, golden answers and key points), so it is listed in `.gitignore` for now. The judge pairs and completeness cases that were pushed earlier already quote a few short passages. You decide whether the golden set may be public.

### Part B: After building (interview questions)

1. **Scenario:** The checker reports "no fixed chunk holds half of '...', so it can never be found" for one question. What does that mean for that question's score under fixed chunking, and what would you change?
2. **Scenario:** A reviewer points out that the no-answer question about deploying a model as a web service is partly answered by a sentence on page 27 of your notes. What do you do with the question, what happens to the counts and the checker, and what can the checker not tell you?
3. **Normal:** Why are the golden answers written from the documents instead of copied from what the system answered and kept when they looked right?

Status: not answered yet.


## Step 14: Automatic metrics

Plan item: Phase 4, item 2 (answer correctness, faithfulness, retrieval relevance and citation accuracy, run on every pipeline change)

### Part A: Before building

#### What we're building
One command, `python -m hybrid_rag.metrics`, that sends the golden questions through the whole pipeline, scores every answer on four measures, prints a report per kind of question, saves the run and compares it with the previous one.

#### Why
- Steps 10 to 12 told us whether an answer is supported by its own sources. They never told us whether the answer is **correct**, or whether a change made the system better or worse.
- "Run the full suite on every pipeline change" only works if the suite is one command with saved numbers to compare.
- Step 15 (comparing the chunking strategies) is this same report run once for each strategy.

#### The four measures
| Measure | Question it answers | How |
|---|---|---|
| Correctness | Does the answer state what the golden answer says? | A judge model marks each key point covered, partial or missing, and says whether the answer contradicts the golden answer. Score = share of key points covered (partial counts half); a contradiction scores 0. |
| Faithfulness | Is every claim backed by the five chunks the answer model saw? | The same judge request grades each claim against all five chunks together. |
| Citation accuracy | Does the chunk a claim cites support that claim? | The Step 10 pairs, with the same rules word for word. |
| Retrieval relevance | Did the right chunks reach the answer model? | No judge. Each question's required evidence groups are looked for in the five final chunks: share found, "all found", and the rank of the first. |

Questions with no answer in the documents get a **refusal check** instead (did the system decline?), and an answerable question that was refused scores 0 for correctness (a false refusal).

#### Decisions (4 December 2026, all the recommended ones)
1. The correctness grading is part of the existing judge request, so a question costs one answer request and one judge request in the best case.
2. Faithfulness is judged against all five chunks, separately from citation accuracy, because a true claim that cites the wrong chunk is a citation error and not a hallucination.
3. A multi-hop question needs every evidence group to score 1.0; ambiguous questions score the share of readings found, and their key points name the readings.
4. Correctness is the share of key points covered, with a contradiction scoring 0.
5. The judge is tested on 6 hand-made cases (one request).
6. `--retrieval-only` (no answer or judge request) and `--only` make repeat runs cheap.
7. Each run is compared with the previous run of the same split, mode and chunking strategy, on the questions both scored. The test split asks you to type "test" first.

### What was built
- **`src/hybrid_rag/metrics/`**: `judge.py` (the one combined judge request and the three per-answer scores), `suite.py` (per-question results and the summary), `report.py` (printing, saving and comparing), `judge_test.py` (the six-case correctness test) and the command.
- **Unknown is never zero.** A grade the judge did not give, or a judge that failed, leaves that number out of every average and is counted in the report (separately for correctness, faithfulness and citation accuracy). A false refusal is the only case that scores 0, because it really is a wrong answer.
- **Separate denominators.** Correctness is averaged over answerable questions only. No-answer questions are reported as refused or answered, so correct refusals do not inflate the headline number.
- **Saved runs** go to `evaluation/runs/` (ignored by Git, because the judge's reasons quote your notes). A comparison only uses runs of the same split, mode and strategy and only the questions both runs scored, and says so when they differ or when the earlier run stopped early. If the free requests run out, the finished questions are still scored, saved and marked as stopped.
- **The test split** needs the word "test" typed at a prompt inside the command itself, and a script with nobody to ask does not run it.
- **`golden_checks/`** has new scripts 06a, 06b, 06c and 07 for these runs.
- **Tests:** 385 pass (30 new).

### First results (4 December 2026; the test split has not been run)
- **Retrieval relevance, all 40 dev questions, structure chunking:** evidence found 0.90 on the 34 answerable ones (lookup 0.91, multi-hop 1.00, ambiguous 0.78), every required group found on 85 percent of them (ambiguous: only 50 percent), MRR 0.82. Two lookup questions (g05 and g25) have their evidence outside the five chunks. All six no-answer questions would be refused.
- **The correctness judge, six hand-made cases:** right grade on 5. The sixth, an answer about zipping files given to a question about sparse storage, was called a contradiction instead of simply wrong; both score 0. No wrong, partial or contradicting answer was called correct.
- **A live run on four dev questions** (g01, m02, a08, n02): the three answerable ones scored correctness 1.00 and faithfulness 1.00; citation accuracy was 1.00, 1.00 and 0.80; n02 was refused. Each of g01 and a08 had one claim with no citation.
- **What a question costs.** The four-question run used 14 free-model requests for three answers, more than the two per answer I predicted, and I have not yet confirmed why. A one-question check showed 2 requests for the answer (no model skipped, so probably a switch away from a used-up key, which happens once per run) and 2 for the judge (a second judge model answered). Each run now saves which models were skipped for every answer and judge request, so the next real run shows where the requests go. Until then, plan a full dev run as somewhere between 70 and 150 requests, and use `--only` to split it.

### Limits to know
- Correctness is a model's opinion of the answer against key points that I wrote. The six-case test shows the judge is not wildly off; it does not show it is right on every case.
- Faithfulness here is judged from the five chunks only. A claim true in the real world but absent from the chunks counts as unsupported, which is what we want.
- 34 answerable questions give rough numbers (one question is about 3 points), and the comparison between runs can be noise.
- The Step 11 confidence score is not yet tested against correctness. That is left for Step 15 or later.

### Part B: After building (interview questions)

1. **Scenario:** After a change, faithfulness rises from 0.93 to 0.96 on the dev set but correctness falls from 0.80 to 0.71. A colleague says to keep the change because faithfulness improved. What do you look at first in the report, and what could make both numbers move this way?
2. **Scenario:** A full run stops after 21 of 34 dev questions because the free requests ran out. What is saved, what does the next run's comparison do with it, and why must the missing 13 not be treated as zeros?
3. **Normal:** Faithfulness and citation accuracy are separate numbers. Give an example of a claim that is faithful but not citation-accurate, and say which failure is worse for a reader of the answer, and why.

Status: not answered yet.


## Step 15: Chunking strategy comparison

Plan item: Phase 4, item 3 (run the same eval suite across the three chunking strategies and report which wins on which metrics)

### Part A: Before building

#### What we're building
A report that puts fixed, structure-aware and semantic chunking side by side on the same questions with the same models, and says which one wins on which measure and by how much. It is built **only from saved results**: it asks no question and makes no request, so producing it is free, and the expensive runs can be spread over several days.

#### Why
- Earlier chunking comparisons were on retrieval alone. Step 14 gives answer-level numbers (correctness, faithfulness, citation accuracy), and chunk size changes what the answer model reads, so the best retrieval score is not necessarily the best answer.
- It decides which strategy is the default and gives concrete numbers for the case study.

#### How it works
- Each strategy is run on its own with `python -m hybrid_rag.metrics --strategy <name>`, which saves a run. The report command (`python -m hybrid_rag.metrics.compare`) reads the saved runs. For each strategy it takes the latest saved result of every question (so a strategy can be run in parts, on different days, with `--only`) and compares only the questions that all strategies were scored on.
- **The decision rule was written before any numbers were looked at:** compare each pair on correctness, then faithfulness, then retrieval relevance (relevance then MRR for retrieval-only comparisons). The first metric where one strategy is ahead by a bootstrap range that excludes zero decides that pair. The strategy that wins the most pairs wins. If nothing separates the leaders, the one that shows the answer model the least text wins, and the report says plainly that it was a tie broken by cost and not a quality win.
- **Noise is shown, not hidden:** per-question wins, ties and losses and a 95 percent bootstrap range on every difference (a fixed seed, so the same runs always give the same report).
- **Warnings:** different models answering or judging under different strategies (the free chain falls back to another model when one is busy), different settings between runs (weights, threshold, reranker, embedding model), and answers the judge could not grade.
- **Report contents:** chunk statistics (count, mean, median, longest), results for all answerable questions and for each kind, the no-answer questions, the pairwise differences, the verdict and the cautions. It is saved in `evaluation/reports/` and holds only numbers and question ids.
- **The test split** is not used to choose. The report command asks for the word "test" before it will show test results, and the plan is to run the test set once, for the chosen strategy only.

#### Decisions (4 December 2026, all the recommended ones)
1. Noise shown with wins, ties and losses plus a bootstrap range. 2. The decision rule above, fixed in advance. 3. Retrieval-only for all three (free), then full runs over several days. 4. Models listed per strategy with a warning if they differ (no model is pinned). 5. Decide on dev; test once, for the chosen strategy. 6. The default strategy is changed only after you have seen the report. 7. The report file contains numbers only.
You also asked that the report command work entirely from saved results, so that it stays free and the evaluations can be spread over several days. It does, and a test blocks all network access while it runs.

### What was built
- `src/hybrid_rag/metrics/compare.py` (the report command) and a new field on every run result, the characters of chunk text shown to the answer model.
- `golden_checks/08a`, `08b`, `08c` and `STEP_15_COMMANDS.md`.
- **Tests:** 398 pass (13 new in `tests/test_compare.py`).

### First results (4 December 2026; retrieval only, dev split; the full runs of fixed and semantic have not been done)
| strategy | chunks | mean characters | evidence found | all found | MRR | characters shown to the model |
|---|---|---|---|---|---|---|
| fixed | 173 | 796 | 0.97 | 0.94 | 0.86 | 3982 |
| structure | 219 | 571 | 0.90 | 0.85 | 0.82 | 3154 |
| semantic | 208 | 579 | 0.93 | 0.91 | 0.82 | 3119 |

- Fixed looks best, but the report says the differences are **within noise**: for example fixed against structure on evidence found is +0.069 with a range of 0.000 to +0.157, and 3 questions won, 31 tied, 0 lost. No pair is clearly separated, so by the rule the cheapest strategy (semantic, 3119 characters) wins **as a tie broken by cost**, which is not a quality win.
- **The warning to keep in mind:** fixed chunks are about 40 percent longer, so the model sees about 800 more characters. A hit is judged by position and larger chunks are easier to hit, which flatters fixed. The characters-shown column is there for that reason.
- All six no-answer questions would be refused under every strategy.
- **The decision waits for the full runs.** Correctness, faithfulness and citation accuracy have not been measured per strategy yet (only structure has a small live run of 4 questions).

### Limits to know
- 34 answerable dev questions are too few to separate strategies that differ by a few points. A tie means the questions could not tell them apart, not that they are the same.
- Runs of different strategies may use different answer or judge models on different days. The report warns, but cannot remove that effect.
- The comparison covers one corpus (two sets of machine-learning notes), one chunk size (800 with an overlap of 100) and one retrieval setting.

### Part B: After building (interview questions)

1. **Scenario:** The report shows fixed chunking with correctness 0.78 against semantic 0.74, a range of -0.06 to +0.14 and wins, ties and losses of 5, 20 and 4. A teammate wants to make fixed the default today. What do you tell them, and what would you do to get a real answer?
2. **Scenario:** Fixed and semantic are tied on every quality measure, but fixed shows the answer model about 4,000 characters per question and semantic about 3,100, so the rule picks semantic. Give two reasons that is sensible and one reason it could still be the wrong choice.
3. **Normal:** Why is the comparison command built to read saved results instead of running the questions itself, and what can go wrong when the saved results for the three strategies were made on different days?

Status: not answered yet.


## Step 16: The web service (FastAPI)

Plan item: Phase 5, item 1 (a FastAPI service with POST /v1/ask, GET /v1/documents, POST /v1/ingest and OpenAPI documentation)

### Part A: Before building

#### What we're building
The question-answering pipeline as a web service. Other programs, and the dashboard in Step 17, ask questions over HTTP instead of typing commands.

| Endpoint | What it does |
|---|---|
| `POST /v1/ask` | Takes a question and returns the answer, the numbered citations with each chunk's text and relevance, the claim-by-claim check, the confidence by part, the models used and what the request cost. A refusal is a normal reply with `answered: false`, the closest passages and where to look. |
| `GET /v1/documents` | Lists loaded documents, with the chunks each strategy's index holds for them and the strategies that are missing them. |
| `POST /v1/ingest` | Takes an uploaded file, chunks it, embeds only what the cache lacks and adds it to the index. |
| `GET /v1/health` | Reports whether the index is ready and which models and how many keys are set. |

Interactive documentation is at `/docs` and `/redoc`, and the OpenAPI document is saved in `docs/openapi.json`.

#### Why
The dashboard (Step 17) and Docker (Step 18) both need a service to talk to. It is also the first time the project can be used by someone who does not type commands.

#### Decisions (4 December 2026, all the recommended ones)
1. A question uses one answer request plus one judge request by default (the full confidence breakdown); `verify: false` skips the judge. **Measured on a real question: about 4 free requests and 44 seconds**, because models are skipped and keys switched, so plan on more than two.
2. `search` is `hybrid` or `dense`, and `strategy` is fixed, structure or semantic (default structure), so the dashboard's side-by-side toggle needs no extra backend work.
3. Ingest is synchronous, for the fixed or structure strategy only (semantic chunking embeds every sentence, far too many free requests for an upload), up to 20 MB, for the file types the loader reads.
4. While a document is being added, questions are turned away with a clear 503 and a Retry-After header, and only one ingest runs at a time.
5. An optional `API_TOKEN` is required for `/v1/ingest`, and each client is limited to 20 questions a minute (`API_RATE_LIMIT_PER_MINUTE`), because every question spends free-model requests. When every key has used its free requests, `/v1/ask` returns a 503 that says when to retry (the reset, 05:30 IST) and still carries the closest passages; other temporary failures stay a normal refusal.
6. Every error has one JSON shape: `{"error": {"code", "message", "detail"}}`.
7. Run it with `python -m hybrid_rag.api`.

### What was built
- **`src/hybrid_rag/api/`**: `service.py` (everything the service does, with no web code, so it is tested directly), `app.py` (the routes, errors, token and rate limit), `models.py` (the request and response shapes, which also make the OpenAPI document) and the run command.
- **The models start lazily.** The service starts even with a missing key and says so in `/v1/health` and in a 503, instead of crashing.
- **A failed ingest changes nothing.** Before touching anything the service copies what an ingest may change (the stored originals, the records and the chunk file). If the embedding service fails halfway (for example the free requests run out), everything is put back and questions keep working. The index itself is only touched after all new chunks have been embedded.
- **Same file twice changes nothing; a changed file with the same name replaces the old version** (and its old chunks leave the index).
- **A stale index is reported.** Documents added to one strategy are not in the others. `/v1/documents` shows which strategies are missing each document, and `/v1/ask` warns when the strategy it searched lacks a loaded document.
- **The embedding cache became thread-safe**, because a web server answers from several threads.
- **Tests:** 429 pass (31 new, all with pretend models and no network). Empty settings (as in `.env.example`) mean the defaults, and a bad number gives a clear error. The judge runs after the index is released, and an ingest waits up to two minutes for a running question.
- **New files for running it:** `golden_checks/09a`, `09b`, `09c`, `STEP_16_COMMANDS.md`, settings in `.env.example`, and the dependencies in `pyproject.toml` (fastapi, uvicorn, python-multipart, and httpx for the tests).

### First results (4 December 2026, on your real notes)
- `GET /v1/health` and `GET /v1/documents` answer instantly: both PDFs are listed (91 and 38 pages) with 130 and 43 fixed, 164 and 55 structure, and 156 and 52 semantic chunks.
- `POST /v1/ask` on a spam-filter question was answered in 44 seconds with five cited sources from your notes, four claims verified and one without a citation, confidence 0.83 (retrieval 0.77, coverage 0.80, completeness 1.00) and 4 free-model requests. The question about transformers was refused in under a second, with no free request.
- Uploading was tested with pretend models only, so your real data was not changed. **Every real upload (including "Try it out" on `/docs`) permanently changes the `data/` folder that the golden set and the Step 13 to 15 numbers depend on.** Try uploads with `--data-dir` pointed at a copy.

### Limits to know
- Free models are slow and limited: a question can take tens of seconds and uses several of the 50 free requests a day per key. The rate limit protects the service from being swamped, not the daily free allowance.
- While a document is added, questions get a 503. That is simple and safe, but it is not a busy service's design.
- Adding a document updates one strategy only. The other strategies' indexes are rebuilt with the commands from earlier steps.
- Uploaded files are not scanned. The token and the size limit are the only protection, so do not expose `/v1/ingest` publicly without a token.
- No login for questions: anyone who can reach the service can spend the free requests.

### Part B: After building (interview questions)

1. **Scenario:** Two users ask a question while a third uploads a new PDF at the same moment. What does each of them get, and why does the service turn the questions away instead of letting them run?
2. **Scenario:** A script sends 100 questions in one minute to your public demo. What stops it, what does that protect, and what does it not protect?
3. **Normal:** Why is "the documents do not hold the answer" returned as a normal 200 reply with `answered: false`, instead of an error status?

Status: not answered yet.


## Step 17: The query dashboard

Plan item: Phase 5, item 2 (a frontend with the answer and clickable citations, the retrieved chunks ranked by relevance, confidence by dimension, and a hybrid versus dense comparison side by side)

### Part A: Before building

#### What we're building
A web page (Streamlit) where you type a question and see the whole result without reading JSON: the answer with each `[1]` turned into a link to its source, the five sources best first with their relevance, the claim-by-claim check, the confidence as rings (retrieval, coverage, completeness, and the total with the weakest part named), and a section that compares the searches side by side. A refusal is shown as what was found and where to look.

#### Why
It is the part reviewers see first, and it makes the earlier steps visible: refusals, confidence by part and the claim check stop being JSON.

#### Decisions (4 December 2026, all the recommended ones, plus your wish for a futuristic, interactive and professional look)
1. Streamlit rather than React.
2. The comparison uses a new free search-only endpoint, `POST /v1/search`, with an optional button that writes both full answers.
3. A keyword-only column next to hybrid and dense.
4. Citation numbers are links that jump to the source card and light it up.
5. The dashboard never imports the pipeline: it talks to the web service only (`API_URL`), which is what lets Step 18 run it as its own container.
6. No upload from the dashboard (it would change your real `data/` folder): it lists the documents only.
7. Tests with a fake service, and scripts and a commands file as before.

### What was built
- **`POST /v1/search`** in the web service (retrieval only, no free-model request). For each search (hybrid, dense, keyword) it returns the first 10 candidates before reranking, how far the reranker moves each, and the five chunks the answer model would see after reranking. One reranker call scores every chunk any search found. 6 new tests; 37 service tests in all.
- **The dashboard** in `src/hybrid_rag/dashboard/`: the page, a client for the service, a dark glass-and-neon theme with restrained motion (rings that draw themselves, cards that rise in, relevance bars that grow, a live timer with a scanning bar while a slow free model works, and a flash on the source you jump to; all of it switched off for readers who ask for reduced motion), and the HTML pieces. Start it with `python -m hybrid_rag.dashboard`.
- **Interactive:** example questions and earlier questions in the sidebar (clicking one shows it without asking again), settings for chunking strategy, search mode, claim check on or off and a custom refusal threshold, a choice of which searches to compare and a switch between "before" and "after reranking", "Write both answers", a download button for the raw result, and a question can be passed in the address (`?q=...`).
- **Honest about what is unknown:** an unknown confidence part is a dashed empty ring, never a zero, and a declined answer shows "no total". The run strip lists what really happened (which model answered, which judged, what it cost), not an invented progress bar.
- **Safe by construction:** text from documents and models reaches the page only after HTML escaping, so a passage that contains markup is shown as text. A test feeds it `<script>` and `<img onerror>`.
- **A choice that changed during the build:** Streamlit's tabs jump back to the first tab whenever a widget inside them changes, which made the comparison view unusable. I replaced them with a selector that remembers its choice.
- **A slow question survives you touching the page.** Streamlit stops the running script whenever you click anything, and a question takes up to a minute and spends free-model requests. The first version would have lost the answer (and the requests) if you clicked a toggle while waiting. Now each question runs in a background job that writes its result into the history, and the page waits for it again after any click. I checked this in the browser by changing the search mode in the sidebar three seconds into a five-second question: the answer still arrived and the earlier-questions list had one entry. The demo service answers instantly, so neither the screenshots nor the first tests could have shown this.
- **Tests:** 481 pass (52 new). The page itself is tested with Streamlit's app tester and a fake service.
- **Screenshots** are in `docs/screenshots/`. They were first made with a demo service that used pretend models; on 5 December they were replaced by captures of the real system answering from the public sample (see the deployment section). The number of API keys is shown only in the sidebar's Connection box, not in the page header.

### First results (4 December 2026)
- Checked in a real browser: the answer with clickable citations (clicking `[3]` scrolls to source 3 and lights it up), the rings, the sources, the claim check, the comparison (before and after reranking) and the refusal and offline views.
- Against your real service and notes: the page shows "3 of 3 indexes ready", lists both PDFs, and refuses the transformer question in under a second with the closest passages, at no free-model request.
- **A finding from the comparison:** on a real spam-filter question the three searches (hybrid, dense and keyword) gave the answer model exactly the same five chunks. They found them in a different order (for example the first chunk was 2nd in hybrid and 3rd in dense and keyword), and the reranker settled the order. So after reranking the hybrid and dense choice made no difference on this question. The difference is visible only before reranking. One question proves nothing; the Step 15 numbers are the evidence.
- Not done in a browser: a full answered question on your real notes (it costs about 4 free requests and 40 seconds). The answered view was checked with the demo service, and the same question was answered earlier through the service itself.

### Limits to know
- Free models are slow, so a question takes 20 to 60 seconds. The page shows a live timer, but it cannot show real progress, because the service answers in one piece.
- The dashboard has no login. Anyone who can reach it can use your free requests, so do not expose it publicly as it is.
- The comparison shows what each search found for one question; it is not a measurement. Step 15's report is the measurement.
- The look was checked in Chrome only.

### Part B: After building (interview questions)

1. **Scenario:** One of your documents contains the text `<img src=x onerror=alert(1)>`, and a question retrieves that passage. What happens on the dashboard, and where in the code is it prevented?
2. **Scenario:** On a question the compare section shows exactly the same five chunks for hybrid and dense after reranking. Give two reasons this can happen, say what it does and does not tell you about hybrid search, and say what you would look at next.
3. **Normal:** Why does the dashboard reach the pipeline only through the web service instead of importing it directly?

Status: not answered yet.


## Deployment to Render (free plan): preparing the repository

This is not a numbered step of the plan. You asked to put the application on Render's free plan, and Docker was left out. The work happens in stages: first the repository is prepared (this section), then you create the account and the services one step at a time.

#### What Render's free plan means for this application
Render's free web service has 0.1 CPU and 512 MB of memory, goes to sleep after 15 minutes without traffic (waking takes about a minute), and loses its local files on every restart ([Render's documentation](https://render.com/docs/faq)). The application keeps its index on disk and your notes are private, so:
- **The deployment serves a public sample, not your notes.** The free plan cannot keep your notes (they are not in the repository and a restart would erase them), and a public link would let anyone read them. Your notes stay on your Mac.
- **The index is committed to the repository** (`sample_data/`), because it cannot be built or kept on the server. The embeddings of the four example questions are committed too, so waking the service does not spend a free embedding request on them.
- **Two separate services**, the API and the dashboard, because each needs about 200 MB and the free limit is 512 MB.

#### What was prepared
- **A public sample corpus** (`sample_corpus/`): short documents written for this project. The first six (learning algorithms, bag of words, regression, SVMs, overfitting, gradient descent) were later joined by six more (see below). It answers the dashboard's example questions and says nothing about transformers, so the refusal demo still works. Its indexes (fixed, structure, semantic) are in `sample_data/` (11 MB). The 0.38 refusal threshold works on it: the answerable examples score 0.80 to 0.89 and the transformer question scores 0.01.
- **`render.yaml`**, the Blueprint: two free Python web services. Secrets are marked `sync: false`, so Render asks for them and they are never written in the file.
- **`deploy/requirements.lock.txt`**: every package pinned to the exact version that was tested (115 of them, runtime only), and `.python-version` set to 3.13 because Render's default is newer than the version used here.
- **The service refuses to run open.** On Render (or with `API_PROTECT_QUESTIONS` on) the questions, searches and document list need the token too, checked before the rate limit so a stranger cannot use up a real user's allowance, and the service will not start without `API_TOKEN`.
- **A password for the dashboard.** Nothing is drawn and no request is made until it is right; on Render the page refuses to open without one. A wrong try makes the next wait longer.
- **Waking up.** A sleeping service answers with a timeout or a plain 502, 503 or 504 from Render's proxy. The dashboard now recognises that, shows a "waking up" card and keeps trying for up to 150 seconds, instead of declaring the service offline. A refused connection (nothing running) is still reported at once.
- **A README** for the repository.
- **Tests:** 513 pass (32 new). They check the Blueprint (free plans, ports, secrets never in the file), the lock file, that the committed index matches the sample documents and the default embedding model, that the example questions are already embedded, and the password, token and wake-up behaviour.
- **Checked on this Mac:** a clean environment built only from the lock file and `pip install --no-deps .` imports everything, passes `pip check`, and the API started from it (as Render would, with the Render setting on) turns away a question without the token and serves one with it. The password page was checked in a browser.

#### Known limits of this deployment
- Not tested on Render itself: Render runs Linux and this was checked on a Mac, so the first build may reveal a package that has no Linux version.
- Every visitor reaches the API from the dashboard's single address, so the 20-questions-a-minute limit is one shared bucket.
- A wrong-password delay is per browser session, so it slows a person down but does not stop a determined script. Use a long password.
- The wake-up takes about a minute per service, and the first question after a sleep may take two minutes or more.
- Uploads (`/v1/ingest`) are lost whenever the service restarts.


#### Update, 5 December 2026: the sample was too small, and a "live demo" front door was added
- **What went wrong:** the first deployed question, "explain intersection and union with examples", was refused. That was correct behaviour: the six-document sample had nothing on sets, and the best relevance was 0.02, far below the 0.38 minimum. Your own notes cover probability, so the same question worked on your Mac. The refusal showed the feature working, but it made the demo look broken.
- **The sample now has twelve documents.** Six more original documents were written: vectors and notation, derivatives and gradients, probability (sets, union and intersection, with die and email examples), Bayes' rule and naive Bayes, maximum likelihood and MAP, and neural networks. Transformers, attention, k-means, convolution, precision and recall are still absent on purpose, so the refusal demo keeps working. The indexes were rebuilt (fixed 44, structure 59, semantic 55 chunks) and the five example questions are cached.
- **Checked with the real system:** "Explain intersection and union with examples." now retrieves the probability document at relevance 0.83 and was answered with real free models in about 16 seconds, with citations to the right passages and correct die and email examples; the transformer question still scores 0.02 and is refused.
- **A "What this demo knows" box** on the empty page lists the topics (made from the file names), and a refusal shows "The documents cover ..." so a visitor learns what to ask. It can be switched off with `DASHBOARD_SHOW_TOPICS=false`.
- **The README is now the front door.** It leads with the live link, the warning "First load takes about a minute" (free hosting sleeps after 15 idle minutes), a looping animation and three screenshots captured from the real system. A visitor who does not want to wait can still see it working. A narrated demo video is the one thing still to add.
- **Performance changes** (committed earlier): no file watching in production, the waiting timer redraws once a second, the document list is requested once a minute, and the search comparison is off by default on Render.
- **One honest observation:** answers written as bullet lists give each bullet as a separate claim, and the model often cites once for a group of bullets, so the claim check reports "uncited" claims and the coverage part of the confidence is lower than the answer deserves (the union and intersection answer scored coverage 0.50 and confidence 0.73 although both citations are right). Treating the bullets under a cited sentence as covered by it is a possible improvement.
- **Tests:** 528 pass.
