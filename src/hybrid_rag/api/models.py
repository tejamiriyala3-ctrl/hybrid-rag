"""The shapes of what the service accepts and returns (they also build the OpenAPI document)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Strategy = Literal["fixed", "structure", "semantic"]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, description="The question, in plain words.")
    strategy: Strategy = Field("structure", description="Which chunking strategy's index to search.")
    search: Literal["hybrid", "dense"] = Field(
        "hybrid",
        description="hybrid merges meaning-based and keyword search (0.7 / 0.3); dense uses meaning-based search only.",
    )
    verify: bool = Field(
        True,
        description="Ask a judge model whether each cited chunk supports its claim and whether the question "
        "was fully answered, which gives the full confidence breakdown. This costs one more free-model "
        "request; with false only the retrieval part of the confidence is known.",
    )
    min_confidence: float | None = Field(
        None, ge=0, le=1,
        description="No answer is written when the best chunk's relevance score is below this. "
        "Default: the server's setting (0.38 unless changed).",
    )

    model_config = ConfigDict(json_schema_extra={"examples": [
        {"question": "What are the three building blocks of a learning algorithm?", "strategy": "structure",
         "search": "hybrid", "verify": True}
    ]})


class SourceOut(BaseModel):
    number: int = Field(description="The citation number: [1] in the answer is this source.")
    chunk_id: str
    source_file: str
    heading_path: str | None = None
    page_number: int | None = None
    text: str = Field(description="The original text of the chunk.")
    relevance: float = Field(description="The reranker's relevance score, 0 to 1.")
    cited: bool = Field(description="Whether the answer cites this chunk.")


class PassageOut(BaseModel):
    source_file: str
    heading_path: str | None = None
    page_number: int | None = None
    relevance: float
    excerpt: str


class DocumentHintOut(BaseModel):
    source_file: str
    relevance: float
    headings: list[str]


class RefusalOut(BaseModel):
    reason: Literal["low_retrieval", "model_declined", "unavailable"]
    detail: str
    relevance: float | None = Field(None, description="The best chunk's relevance score.")
    threshold: float | None = None
    passages: list[PassageOut] = Field(description="The closest passages: what was found, not answers.")
    missing_terms: list[str] = Field(description="Words of the question that appear in none of those passages.")
    documents: list[DocumentHintOut] = Field(description="Documents worth checking by hand.")


class ClaimSourceOut(BaseModel):
    source: int
    verdict: Literal["supported", "partial", "unsupported"] | None = None
    reason: str = ""


class ClaimOut(BaseModel):
    claim: str
    status: Literal["verified", "warning", "unsupported", "uncited", "unjudged"]
    cited: list[int]
    sources: list[ClaimSourceOut]


class PartOut(BaseModel):
    text: str = Field(description="One thing the question asks for.")
    status: Literal["addressed", "partial", "missing"]


class VerificationOut(BaseModel):
    judge_model: str | None = None
    claims: list[ClaimOut]
    counts: dict[str, int]
    parts: list[PartOut] | None = None
    error: str | None = None
    note: str | None = None


class ConfidenceOut(BaseModel):
    total: float | None = Field(None, description="Weighted average of the known parts; None if it declined.")
    retrieval: float | None = Field(None, description="The best chunk's relevance score.")
    coverage: float | None = Field(None, description="Share of claims a cited chunk supports.")
    completeness: float | None = Field(None, description="Share of what the question asks that is addressed.")
    weakest: str | None = None
    incomplete: bool = Field(description="A part was unknown and left out of the total.")
    details: dict[str, str]
    notes: list[str]


class ModelsOut(BaseModel):
    answer: str | None = Field(None, description="The model that wrote the answer.")
    judge: str | None = None
    skipped: list[str] = Field(description="Models tried first and skipped, with the reason.")


class UsageOut(BaseModel):
    free_requests: int = Field(description="Free-model requests used (approximate when several questions run at once).")
    rerank_calls: int
    rerank_cost_usd: float
    embeddings_sent: int = Field(description="Texts sent to the embedding service (the question, unless saved).")
    embeddings_reused: int


class AskResponse(BaseModel):
    question: str
    answered: bool = Field(description="False when no answer was written; see refusal.")
    answer: str | None = None
    refusal: RefusalOut | None = None
    sources: list[SourceOut] = Field(description="The chunks retrieved, best first, whether or not an answer was written.")
    cited: list[int]
    invalid_citations: list[int] = Field(description="Cited numbers that match no source.")
    verification: VerificationOut | None = None
    confidence: ConfidenceOut
    models: ModelsOut
    usage: UsageOut
    strategy: Strategy
    search: Literal["hybrid", "dense"]
    warnings: list[str]
    elapsed_seconds: float


SearchMode = Literal["hybrid", "dense", "keyword"]


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    strategy: Strategy = "structure"
    modes: list[SearchMode] = Field(
        default_factory=lambda: ["hybrid", "dense", "keyword"], min_length=1, max_length=3,
        description="Which searches to run and compare. keyword needs no embedding.",
    )
    min_confidence: float | None = Field(None, ge=0, le=1, description="Used only to say whether each mode would refuse.")

    model_config = ConfigDict(json_schema_extra={"examples": [
        {"question": "Why does overfitting happen?", "strategy": "structure", "modes": ["hybrid", "dense"]}
    ]})


class CandidateOut(BaseModel):
    rank: int = Field(description="Position in this search's own ranking, before reranking.")
    reranked_rank: int = Field(description="Position among all this search's candidates after reranking.")
    chunk_id: str
    source_file: str
    heading_path: str | None = None
    page_number: int | None = None
    score: float = Field(description="This search's own score (its scale depends on the search).")
    excerpt: str
    dense_rank: int | None = Field(None, description="Hybrid only: rank in the dense search, if found there.")
    keyword_rank: int | None = Field(None, description="Hybrid only: rank in the keyword search, if found there.")


class FinalOut(BaseModel):
    number: int
    chunk_id: str
    source_file: str
    heading_path: str | None = None
    page_number: int | None = None
    text: str
    relevance: float
    before_rank: int = Field(description="Position before reranking.")


class ModeResult(BaseModel):
    mode: SearchMode
    score_kind: str = Field(description="What the candidates' scores mean in this mode.")
    candidates: list[CandidateOut] = Field(description="The first 10 of the 20 candidates, before reranking.")
    final: list[FinalOut] = Field(description="The five chunks the answer model would see, after reranking.")
    best_relevance: float | None = None
    would_refuse: bool = Field(description="The best relevance is below the minimum, so no answer would be written.")


class SearchResponse(BaseModel):
    question: str
    strategy: Strategy
    results: list[ModeResult]
    threshold: float
    same_final: bool = Field(description="Every mode would show the answer model the same five chunks.")
    usage: UsageOut
    warnings: list[str]
    elapsed_seconds: float


class DocumentOut(BaseModel):
    doc_id: str
    source_file: str
    records: int = Field(description="Pages for a PDF, sections for other files.")
    pages: int | None = None
    characters: int
    added: str = Field(description="When it was loaded (ISO time).")
    chunks: dict[str, int] = Field(description="Indexed chunks per chunking strategy.")
    missing_from: list[str] = Field(description="Strategies that have an index but not this document.")


class StrategyOut(BaseModel):
    indexed: bool
    chunks: int
    embedding_model: str | None = None


class DocumentsResponse(BaseModel):
    documents: list[DocumentOut]
    strategies: dict[str, StrategyOut]


class IngestResponse(BaseModel):
    file: str
    status: Literal["loaded", "duplicate"] = Field(description="duplicate: this exact file is already indexed.")
    doc_id: str
    records: int
    replaced: int = Field(description="Older versions of a file with this name that were removed.")
    strategy: Strategy
    chunks_total: int = Field(description="Chunks of all documents in this strategy.")
    chunks_indexed: int
    duplicates_skipped: int
    embeddings_sent: int
    embeddings_reused: int
    elapsed_seconds: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ready: bool = Field(description="The default strategy's index is built.")
    strategies: dict[str, StrategyOut]
    embedding_model: str
    rerank_model: str
    answer_models: list[str]
    api_keys: int = Field(description="OpenRouter keys found in the settings.")
    ingest_needs_token: bool
    rate_limit_per_minute: int
    free_requests_since_start: int


class ErrorDetail(BaseModel):
    code: str
    message: str
    detail: object | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
