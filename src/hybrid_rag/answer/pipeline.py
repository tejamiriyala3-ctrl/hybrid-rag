"""From a question to an answer with numbered sources.

Retrieve (dense and keyword, merged), rerank to the best five, show those five to
the language model as numbered blocks, and read back which numbers it cited.
"""

from dataclasses import dataclass

from ..embeddings import Embedder
from ..indexing import Indexes
from ..llm import Chat, ChatReply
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


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    declined: bool  # the model said the documents do not hold the answer
    sources: list[RerankedResult]  # block [1] is sources[0], and so on
    cited: list[int]  # numbers of the blocks the answer cites
    invalid: list[int]  # cited numbers that match no block
    reply: ChatReply  # which model answered, and which were skipped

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
) -> Answer:
    question = check_request(question, TOP_N)
    candidates = hybrid_search(indexes, question, embed, model, dense_weight, CANDIDATES)
    sources = rerank(question, candidates, reranker)[:TOP_N]
    reply = chat(build_messages(question, [source.chunk for source in sources]))
    citations = read_citations(reply.text, len(sources))
    return Answer(
        question, reply.text, is_decline(reply.text), sources, citations.valid, citations.invalid, reply
    )
