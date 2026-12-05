"""What the web service does, without any web code, so it can be tested directly.

One `Service` holds the models (created on first use, so the service starts even when
a key is missing), the loaded indexes of each chunking strategy, and a lock that keeps
questions away from an index while a document is being added to it.
"""

import json
import os
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from ..answer import answer_question
from ..answer.confidence import Confidence, compute_confidence
from ..answer.refusal import Refusal, check_min_confidence, min_confidence
from ..answer.verify import Verification, verify_answer
from ..chunking import STRATEGIES, ChunkingConfig, build_chunks
from ..embeddings import DEFAULT_MODEL as DEFAULT_EMBEDDING_MODEL
from ..embeddings import CachedEmbedder, EmbeddingError, OpenRouterEmbedder, cache_path
from ..indexing import IndexingError, Indexes, build_index, load_indexes
from ..ingestion.loader import ingest_file
from ..ingestion.readers import READERS
from ..jsonl import read_jsonl
from ..llm import DEFAULT_MODELS, ChatChain, ChatError
from ..openrouter import api_keys
from ..reranking import DEFAULT_MODEL as DEFAULT_RERANK_MODEL
from ..reranking import OpenRouterReranker, RerankError
from ..retrieval import (
    CANDIDATES,
    DENSE_WEIGHT,
    TOP_N,
    RetrievalError,
    check_model,
    check_request,
    fuse,
    keyword_search,
    order_by_score,
    score_chunks,
    search_vector,
)
from .models import (
    AskRequest,
    AskResponse,
    ClaimOut,
    CandidateOut,
    ClaimSourceOut,
    ConfidenceOut,
    DocumentHintOut,
    DocumentOut,
    DocumentsResponse,
    FinalOut,
    HealthResponse,
    IngestResponse,
    ModeResult,
    ModelsOut,
    PartOut,
    PassageOut,
    RefusalOut,
    SearchRequest,
    SearchResponse,
    SourceOut,
    StrategyOut,
    UsageOut,
    VerificationOut,
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
INGEST_STRATEGIES = ("fixed", "structure")  # semantic chunking embeds every sentence: far too many free requests
DRAIN_SECONDS = 120  # how long an ingest waits for running questions to finish (one takes up to a minute)


class ServiceError(Exception):
    """An error the service reports as JSON, with its HTTP status."""

    status = 500
    code = "internal_error"

    def __init__(self, message: str, detail: object = None, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail
        self.retry_after = retry_after


class BadRequest(ServiceError):
    status, code = 400, "bad_request"


class Unprocessable(ServiceError):
    status, code = 422, "invalid_request"


class UnsupportedFile(ServiceError):
    status, code = 415, "unsupported_file_type"


class TooLarge(ServiceError):
    status, code = 413, "file_too_large"


class Conflict(ServiceError):
    status, code = 409, "ingest_in_progress"


class Unavailable(ServiceError):
    status, code = 503, "service_unavailable"


class NotReady(ServiceError):
    status, code = 503, "index_not_ready"


class IndexingBusy(ServiceError):
    status, code = 503, "indexing_in_progress"


def _unavailable(error: Exception) -> Unavailable:
    return Unavailable(str(error))


class Service:
    def __init__(
        self,
        data_dir: Path = Path("data"),
        embedder=None,
        reranker=None,
        chat=None,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        default_strategy: str = "structure",
    ) -> None:
        self.data_dir = data_dir
        self.max_upload_bytes = max_upload_bytes
        self.default_strategy = default_strategy
        self._embed, self._reranker, self._chat = embedder, reranker, chat
        self._tools_lock = threading.Lock()
        self._indexes: dict[str, Indexes] = {}
        self._indexes_lock = threading.Lock()
        self._cond = threading.Condition()  # questions read the index, an ingest writes it
        self._readers = 0
        self._writing = False

    # --- the models ---

    def _tools(self):
        """The embedder, reranker and chat chain, created on first use."""
        with self._tools_lock:
            try:
                if self._embed is None:
                    self._embed = CachedEmbedder(OpenRouterEmbedder(), cache_path(self.data_dir))
                if self._reranker is None:
                    self._reranker = OpenRouterReranker()
                if self._chat is None:
                    self._chat = ChatChain()
            except (EmbeddingError, RerankError, ChatError) as error:
                raise _unavailable(error) from error
            return self._embed, self._reranker, self._chat

    # --- locking ---

    @contextmanager
    def _reading(self):
        with self._cond:
            if self._writing:
                raise IndexingBusy("a document is being added to the index; try again in a moment", retry_after=15)
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                self._cond.notify_all()

    @contextmanager
    def _writer(self):
        with self._cond:
            if self._writing:
                raise Conflict("another document is being added; try again when it has finished")
            self._writing = True  # new questions are turned away from now on
            drained = self._cond.wait_for(lambda: self._readers == 0, timeout=DRAIN_SECONDS)
            if not drained:
                self._writing = False
                raise IndexingBusy("questions are still running; try again in a moment", retry_after=15)
        try:
            yield
        finally:
            with self._cond:
                self._writing = False
                self._cond.notify_all()

    # --- the indexes ---

    def _indexes_for(self, strategy: str) -> Indexes:
        with self._indexes_lock:
            if strategy not in self._indexes:
                try:
                    self._indexes[strategy] = load_indexes(self.data_dir, strategy)
                except IndexingError as error:
                    raise NotReady(str(error)) from error
            return self._indexes[strategy]

    def _processed(self) -> list[tuple[Path, list[dict]]]:
        folder = self.data_dir / "processed"
        return [(path, read_jsonl(path)) for path in sorted(folder.glob("*.jsonl"))] if folder.is_dir() else []

    # --- asking ---

    def ask(self, request: AskRequest) -> AskResponse:
        started = time.monotonic()
        try:
            threshold = (
                check_min_confidence(request.min_confidence) if request.min_confidence is not None
                else min_confidence()
            )
        except RetrievalError as error:
            raise Unprocessable(str(error)) from error
        with self._reading():
            indexes = self._indexes_for(request.strategy)
            embed, reranker, chat = self._tools()
            before = (chat.requests, reranker.calls, reranker.cost, embed.sent, embed.reused)
            try:
                answer = answer_question(
                    request.question, indexes, embed, embed.model, reranker, chat,
                    1.0 if request.search == "dense" else DENSE_WEIGHT, threshold,
                )
            except RetrievalError as error:
                if "index was built with" in str(error):
                    raise NotReady(str(error)) from error
                raise Unprocessable(str(error)) from error
            except (EmbeddingError, RerankError) as error:
                raise _unavailable(error) from error
            warnings = self._stale_warnings(request.strategy, indexes)
        # The judge only reads the answer and its chunks, so a document may be added meanwhile.
        if answer.refusal and answer.refusal.reason == "unavailable" and _all_keys_used(chat):
            raise Unavailable(
                answer.refusal.detail, detail=_refusal_out(answer.refusal).model_dump(),
                retry_after=_seconds_until_reset(chat),
            )
        verification = None
        if request.verify and not answer.declined:
            verification = verify_answer(answer, chat, completeness=True)
        confidence = compute_confidence(answer, verification)
        usage = UsageOut(
            free_requests=chat.requests - before[0], rerank_calls=reranker.calls - before[1],
            rerank_cost_usd=round(reranker.cost - before[2], 6), embeddings_sent=embed.sent - before[3],
            embeddings_reused=embed.reused - before[4],
        )
        return AskResponse(
            question=answer.question,
            answered=not answer.declined,
            answer=None if answer.declined else answer.text,
            refusal=_refusal_out(answer.refusal),
            sources=[
                SourceOut(
                    number=number, chunk_id=s.chunk["chunk_id"], source_file=s.chunk["source_file"],
                    heading_path=s.chunk.get("heading_path"), page_number=s.chunk.get("page_number"),
                    text=s.chunk["text"], relevance=s.score, cited=number in answer.cited,
                )
                for number, s in enumerate(answer.sources, 1)
            ],
            cited=answer.cited,
            invalid_citations=answer.invalid,
            verification=_verification_out(verification),
            confidence=_confidence_out(confidence),
            models=ModelsOut(
                answer=answer.reply.model if answer.reply else None,
                judge=verification.judge.model if verification and verification.judge else None,
                skipped=list(answer.reply.skipped) if answer.reply else [],
            ),
            usage=usage, strategy=request.strategy, search=request.search, warnings=warnings,
            elapsed_seconds=round(time.monotonic() - started, 2),
        )

    def _stale_warnings(self, strategy: str, indexes: Indexes) -> list[str]:
        loaded = {rows[0]["doc_id"] for _, rows in self._processed() if rows}
        missing = loaded - {chunk["doc_id"] for chunk in indexes.chunks}
        if not missing:
            return []
        return [f"the '{strategy}' index does not include {len(missing)} loaded document(s); "
                "add them again with /v1/ingest or rebuild this index"]

    # --- comparing searches ---

    SCORE_KINDS = {"hybrid": "fused rank score (RRF)", "dense": "cosine similarity", "keyword": "BM25 score"}
    SHOWN_CANDIDATES = 10

    def search(self, request: SearchRequest) -> SearchResponse:
        """Retrieval only: what each search finds and what the reranker keeps. No answer is written."""
        started = time.monotonic()
        try:
            threshold = (
                check_min_confidence(request.min_confidence) if request.min_confidence is not None
                else min_confidence()
            )
        except RetrievalError as error:
            raise Unprocessable(str(error)) from error
        modes = list(dict.fromkeys(request.modes))
        with self._reading():
            indexes = self._indexes_for(request.strategy)
            embed, reranker, _ = self._tools()
            before = (reranker.calls, reranker.cost, embed.sent, embed.reused)
            try:
                question = check_request(request.question, TOP_N)
                dense = []
                if "hybrid" in modes or "dense" in modes:
                    check_model(indexes, embed.model)
                    (vector,) = embed([question])
                    dense = search_vector(indexes, vector, CANDIDATES)
                keyword = keyword_search(indexes, question, CANDIDATES)
                lists = {"dense": dense, "keyword": keyword, "hybrid": fuse(dense, keyword, DENSE_WEIGHT)}
                # One reranker call scores every chunk any mode found.
                scores = score_chunks(question, [r.chunk for m in modes for r in lists[m]], reranker)
            except RetrievalError as error:
                if "index was built with" in str(error):
                    raise NotReady(str(error)) from error
                raise Unprocessable(str(error)) from error
            except (EmbeddingError, RerankError) as error:
                raise _unavailable(error) from error
            warnings = self._stale_warnings(request.strategy, indexes)
        results = []
        for mode in modes:
            reranked = order_by_score(lists[mode], scores)
            new_rank = {r.chunk_id: r.rank for r in reranked}
            best = reranked[0].score if reranked else None
            results.append(ModeResult(
                mode=mode, score_kind=self.SCORE_KINDS[mode],
                candidates=[
                    CandidateOut(
                        rank=r.rank, reranked_rank=new_rank[r.chunk_id], chunk_id=r.chunk_id,
                        source_file=r.chunk["source_file"], heading_path=r.chunk.get("heading_path"),
                        page_number=r.chunk.get("page_number"), score=r.score,
                        excerpt=" ".join(r.chunk["text"].split())[:180],
                        dense_rank=getattr(r, "dense_rank", None), keyword_rank=getattr(r, "keyword_rank", None),
                    )
                    for r in lists[mode][: self.SHOWN_CANDIDATES]
                ],
                final=[
                    FinalOut(
                        number=number, chunk_id=r.chunk_id, source_file=r.chunk["source_file"],
                        heading_path=r.chunk.get("heading_path"), page_number=r.chunk.get("page_number"),
                        text=r.chunk["text"], relevance=r.score, before_rank=r.before_rank,
                    )
                    for number, r in enumerate(reranked[:TOP_N], 1)
                ],
                best_relevance=best, would_refuse=best is None or best < threshold,
            ))
        finals = [tuple(f.chunk_id for f in r.final) for r in results]
        return SearchResponse(
            question=question, strategy=request.strategy, results=results, threshold=threshold,
            same_final=len({frozenset(f) for f in finals}) <= 1,
            usage=UsageOut(
                free_requests=0, rerank_calls=reranker.calls - before[0],
                rerank_cost_usd=round(reranker.cost - before[1], 6),
                embeddings_sent=embed.sent - before[2], embeddings_reused=embed.reused - before[3],
            ),
            warnings=warnings, elapsed_seconds=round(time.monotonic() - started, 2),
        )

    # --- listing documents ---

    def _strategy_status(self) -> dict[str, tuple[StrategyOut, Indexes | None]]:
        status = {}
        for strategy in STRATEGIES:
            try:
                indexes = self._indexes_for(strategy)
                model = (indexes.collection.metadata or {}).get("model")
                status[strategy] = (StrategyOut(indexed=True, chunks=len(indexes.chunks), embedding_model=model), indexes)
            except NotReady:
                status[strategy] = (StrategyOut(indexed=False, chunks=0), None)
        return status

    def documents(self) -> DocumentsResponse:
        status = self._strategy_status()
        counts = {
            strategy: _count_by_document(indexes) for strategy, (_, indexes) in status.items() if indexes
        }
        documents = []
        for path, rows in self._processed():
            doc_id = rows[0]["doc_id"]
            pages = [r["page_number"] for r in rows if r.get("page_number") is not None]
            documents.append(DocumentOut(
                doc_id=doc_id, source_file=rows[0]["source_file"], records=len(rows),
                pages=max(pages) if pages else None, characters=sum(len(r["text"]) for r in rows),
                added=datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                chunks={s: counts[s].get(doc_id, 0) for s in counts},
                missing_from=[s for s in counts if doc_id not in counts[s]],
            ))
        documents.sort(key=lambda d: d.source_file)
        return DocumentsResponse(documents=documents, strategies={s: o for s, (o, _) in status.items()})

    # --- adding a document ---

    def ingest(self, path: Path, source_file: str, strategy: str) -> IngestResponse:
        """Load a file, chunk it, embed the new chunks and index them, or change nothing."""
        started = time.monotonic()
        if strategy not in INGEST_STRATEGIES:
            raise BadRequest(
                f"documents can be added with the {' or '.join(INGEST_STRATEGIES)} strategy. Semantic chunking "
                "embeds every sentence, which would use far too many free requests for one upload: "
                "run `python -m hybrid_rag.chunking --strategy semantic` for that."
            )
        if Path(source_file).suffix.lower() not in READERS:
            raise UnsupportedFile(f"file type '{Path(source_file).suffix}' is not supported",
                                  detail=sorted(READERS))
        embed, _, _ = self._tools()  # a missing key stops here, before anything is changed
        with self._writer():
            sent, reused = embed.sent, embed.reused
            snapshot = _Snapshot(self.data_dir, strategy)
            try:
                result = ingest_file(path, source_file, self.data_dir)
                if result.status in ("unsupported", "failed"):
                    raise Unprocessable(f"{source_file} could not be loaded: {result.detail}")
                if result.status == "empty":
                    raise Unprocessable(f"{source_file} has no text to index")
                indexed = self._indexes_for_safe(strategy)
                if result.status == "duplicate" and indexed and result.doc_id in {c["doc_id"] for c in indexed.chunks}:
                    snapshot.discard()
                    return IngestResponse(
                        file=source_file, status="duplicate", doc_id=result.doc_id, records=self._record_count(result.doc_id),
                        replaced=0, strategy=strategy, chunks_total=len(indexed.chunks),
                        chunks_indexed=len(indexed.chunks), duplicates_skipped=0, embeddings_sent=0,
                        embeddings_reused=0, elapsed_seconds=round(time.monotonic() - started, 2),
                    )
                chunks = build_chunks(self.data_dir, ChunkingConfig(strategy))
                findings = build_index(self.data_dir, strategy, embed, embed.model)
                with self._indexes_lock:
                    self._indexes[strategy] = load_indexes(self.data_dir, strategy)
                skipped = sum(f.skipped for f in findings)
            except ServiceError:
                snapshot.restore()
                raise
            except (EmbeddingError, IndexingError, RetrievalError, ChatError) as error:
                snapshot.restore()
                raise _unavailable(error) from error
            except Exception:
                snapshot.restore()
                raise
            snapshot.discard()
        return IngestResponse(
            file=source_file, status="loaded", doc_id=result.doc_id, records=result.records,
            replaced=result.replaced, strategy=strategy, chunks_total=len(chunks),
            chunks_indexed=len(chunks) - skipped, duplicates_skipped=skipped,
            embeddings_sent=embed.sent - sent, embeddings_reused=embed.reused - reused,
            elapsed_seconds=round(time.monotonic() - started, 2),
        )

    def _record_count(self, doc_id: str) -> int:
        path = self.data_dir / "processed" / f"{doc_id}.jsonl"
        return len(read_jsonl(path)) if path.is_file() else 0

    def _indexes_for_safe(self, strategy: str) -> Indexes | None:
        try:
            return self._indexes_for(strategy)
        except NotReady:
            return None

    # --- health ---

    def health(self, ingest_needs_token: bool, rate_limit: int) -> HealthResponse:
        status = self._strategy_status()
        models = self._chat.models if self._chat is not None else (
            [m.strip() for m in os.environ.get("ANSWER_MODELS", "").split(",") if m.strip()] or list(DEFAULT_MODELS)
        )
        keys = len(api_keys())
        ready = status[self.default_strategy][0].indexed
        return HealthResponse(
            status="ok" if ready and keys else "degraded", ready=ready,
            strategies={s: o for s, (o, _) in status.items()},
            embedding_model=self._embed.model if self._embed is not None else os.environ.get(
                "OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            rerank_model=self._reranker.model if self._reranker is not None else os.environ.get(
                "RERANK_MODEL", DEFAULT_RERANK_MODEL),
            answer_models=list(models), api_keys=keys, ingest_needs_token=ingest_needs_token,
            rate_limit_per_minute=rate_limit,
            free_requests_since_start=self._chat.requests if self._chat is not None else 0,
        )


class _Snapshot:
    """A copy of what an ingest may change, so a failure leaves the data as it was."""

    def __init__(self, data_dir: Path, strategy: str) -> None:
        self.data_dir, self.strategy = data_dir, strategy
        self.folder = Path(tempfile.mkdtemp(prefix="rag-snapshot-"))
        for name in ("raw", "processed"):
            source = data_dir / name
            if source.is_dir():
                shutil.copytree(source, self.folder / name)
        chunks = data_dir / "chunks" / f"{strategy}.jsonl"
        self.had_chunks = chunks.is_file()
        if self.had_chunks:
            shutil.copy2(chunks, self.folder / "chunks.jsonl")

    def restore(self) -> None:
        for name in ("raw", "processed"):
            target = self.data_dir / name
            shutil.rmtree(target, ignore_errors=True)
            if (self.folder / name).is_dir():
                shutil.copytree(self.folder / name, target)
        chunks = self.data_dir / "chunks" / f"{self.strategy}.jsonl"
        if self.had_chunks:
            shutil.copy2(self.folder / "chunks.jsonl", chunks)
        else:
            chunks.unlink(missing_ok=True)
        self.discard()

    def discard(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)


def _all_keys_used(chat) -> bool:
    """Has every key used its free requests for the day? Then waiting, not retrying, is the answer."""
    ring = getattr(chat, "ring", None)
    return bool(ring and len(ring.exhausted) >= len(ring.clients))


def _seconds_until_reset(chat) -> int | None:
    resets = getattr(getattr(chat, "ring", None), "resets", None)
    return max(1, int(min(resets) / 1000 - time.time())) if resets else None


def _count_by_document(indexes: Indexes) -> dict[str, int]:
    counts: dict[str, int] = {}
    for chunk in indexes.chunks:
        counts[chunk["doc_id"]] = counts.get(chunk["doc_id"], 0) + 1
    return counts


def _refusal_out(refusal: Refusal | None) -> RefusalOut | None:
    if refusal is None:
        return None
    return RefusalOut(
        reason=refusal.reason, detail=refusal.detail, relevance=refusal.score, threshold=refusal.threshold,
        passages=[
            PassageOut(source_file=p.source_file, heading_path=p.heading_path, page_number=p.page_number,
                       relevance=p.score, excerpt=p.excerpt)
            for p in refusal.passages
        ],
        missing_terms=refusal.missing_terms,
        documents=[DocumentHintOut(source_file=d.source_file, relevance=d.score, headings=d.headings)
                   for d in refusal.documents],
    )


def _verification_out(verification: Verification | None) -> VerificationOut | None:
    if verification is None:
        return None
    return VerificationOut(
        judge_model=verification.judge.model if verification.judge else None,
        claims=[
            ClaimOut(
                claim=check.claim.statement, status=check.status, cited=check.claim.cited,
                sources=[ClaimSourceOut(source=v.source, verdict=v.verdict, reason=v.reason) for v in check.verdicts],
            )
            for check in verification.checks
        ],
        counts={status: verification.count(status)
                for status in ("verified", "warning", "unsupported", "uncited", "unjudged")},
        parts=[PartOut(text=p.text, status=p.status) for p in verification.parts] if verification.parts else None,
        error=verification.error, note=verification.note,
    )


def _confidence_out(confidence: Confidence) -> ConfidenceOut:
    return ConfidenceOut(
        total=confidence.total, retrieval=confidence.retrieval, coverage=confidence.coverage,
        completeness=confidence.completeness, weakest=confidence.weakest, incomplete=confidence.incomplete,
        details=confidence.details, notes=confidence.notes,
    )


def openapi_json(app) -> str:
    return json.dumps(app.openapi(), indent=2, ensure_ascii=False)
