"""From a question to an answer with numbered sources.

Retrieve (dense and keyword, merged), rerank to the best five, show those five to
the language model as numbered blocks, and read back which numbers it cited.

When the best chunk is not relevant enough, or the model says the documents do not
hold the answer, or the model cannot be reached, no answer is returned: the answer
carries a `Refusal` saying what was found and where to look (Step 12).
"""

from dataclasses import dataclass

from ..embeddings import Embedder
from ..indexing import Indexes
from ..llm import Chat, ChatError, ChatReply
from ..reranking import Reranker
from ..retrieval import (
    CANDIDATES,
    DENSE_WEIGHT,
    TOP_N,
    RerankedResult,
    check_request,
    hybrid_search,
    rerank,
)
from .citations import is_decline, read_citations
from .prompt import build_messages
from .refusal import Refusal, build_refusal, check_min_confidence


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    declined: bool  # the model said the documents do not hold the answer
    sources: list[RerankedResult]  # block [1] is sources[0], and so on
    cited: list[int]  # numbers of the blocks the answer cites
    invalid: list[int]  # cited numbers that match no block
    reply: ChatReply | None  # which model answered, and which were skipped; None if none was asked
    refusal: Refusal | None = None  # set whenever declined is True

    @property
    def uncited(self) -> bool:
        """An answer that cites nothing cannot be checked against the documents."""
        return not self.declined and not self.cited


def answer_question(
    question: str,
    indexes: Indexes,
    embed: Embedder,
    model: str,
    reranker: Reranker,
    chat: Chat,
    dense_weight: float = DENSE_WEIGHT,
    min_confidence: float = 0.0,
) -> Answer:
    """`min_confidence` is the lowest best-chunk relevance score that still gets an answer.

    The default 0 never refuses. The command uses the setting chosen from the data.
    """
    question = check_request(question, TOP_N)
    check_min_confidence(min_confidence)
    candidates = hybrid_search(indexes, question, embed, model, dense_weight, CANDIDATES)
    sources = rerank(question, candidates, reranker)[:TOP_N]

    def refused(reason: str, detail: str, text: str = "", reply: ChatReply | None = None) -> Answer:
        refusal = build_refusal(reason, question, sources, detail, min_confidence)
        return Answer(question, text, True, sources, [], [], reply, refusal)

    best = sources[0].score if sources else None
    if best is None:
        return refused("low_retrieval", "nothing was retrieved from the documents")
    if best < min_confidence:
        return refused(
            "low_retrieval",
            f"the closest passage has relevance {best:.2f}, below the minimum {min_confidence:.2f}, "
            "so the answer model was not asked",
        )
    try:
        reply = chat(build_messages(question, [source.chunk for source in sources]))
    except ChatError as error:
        return refused("unavailable", str(error))
    citations = read_citations(reply.text, len(sources))
    if is_decline(reply.text):
        return refused(
            "model_declined", "the model was shown the closest passages and said they do not contain "
            "the answer", reply.text, reply,
        )
    return Answer(question, reply.text, False, sources, citations.valid, citations.invalid, reply)
