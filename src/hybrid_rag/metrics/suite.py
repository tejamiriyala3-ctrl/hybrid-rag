"""Step 14: running the golden questions through the pipeline and scoring every answer.

Each question gets a `QuestionResult`:

- retrieval relevance: how many of the question's required evidence groups sit in the five
  chunks that reached the answer model (no judge needed), and at what rank the first one is;
- for an answerable question: correctness, faithfulness and citation accuracy from the judge,
  where an answer that was refused scores 0 for correctness (a false refusal);
- for a question with no answer in the documents: whether the system refused (a correct
  refusal), which needs no judge either.

A grade that could not be obtained is None and is left out of every average, never
counted as 0. The summary says how many were left out.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields

from ..answer.pipeline import answer_question
from ..evaluation import AnswerSpan, Question, is_hit
from ..indexing import Indexes
from ..llm import Chat, ChatError
from ..retrieval import CANDIDATES, TOP_N, RerankedResult, hybrid_search, rerank
from .judge import Grades, citation_accuracy, correctness, faithfulness, judge_answer

ANSWERABLE_CATEGORIES = ("lookup", "multi-hop", "ambiguous")


@dataclass
class QuestionResult:
    id: str
    category: str
    split: str
    answerable: bool
    refused: bool  # no answer was written (retrieval-only runs: the gate would have refused)
    refusal: str | None  # low_retrieval, model_declined or unavailable
    best_score: float | None  # the best chunk's reranker relevance
    groups_found: int
    groups_total: int
    first_rank: int | None  # rank (1 to 5) of the first chunk holding any required evidence
    correctness: float | None = None  # share of key points stated; None: not graded
    contradiction: bool | None = None
    faithfulness: float | None = None
    citation_accuracy: float | None = None
    claims: int = 0
    claims_ungrounded: int = 0  # claims the five chunks do not support at all
    uncited_claims: int = 0
    judged: bool = False  # the judge graded this answer
    error: str | None = None  # why an answer could not be graded
    answer_model: str = ""
    judge_model: str = ""
    context_chars: int | None = None  # characters of chunk text shown to the answer model (None: unknown)
    details: dict = field(default_factory=dict)  # per-claim and per-point grades, for reading the run

    @property
    def recall(self) -> float | None:
        return self.groups_found / self.groups_total if self.groups_total else None

    @property
    def fully_correct(self) -> bool | None:
        if self.correctness is None:
            return None
        return self.correctness >= 1.0 and not self.contradiction


def result_from_dict(row: dict) -> QuestionResult:
    names = {f.name for f in fields(QuestionResult)}
    return QuestionResult(**{key: value for key, value in row.items() if key in names})


def result_to_dict(result: QuestionResult) -> dict:
    return asdict(result)


def find_evidence(groups: list[list[AnswerSpan]], sources: list[RerankedResult]) -> tuple[int, int | None]:
    """How many required groups the final chunks hold, and the rank of the first chunk holding any."""
    found, first = 0, None
    for group in groups:
        ranks = [n for n, s in enumerate(sources, 1) if any(is_hit(s.chunk, span) for span in group)]
        if ranks:
            found += 1
            first = min(ranks) if first is None else min(first, min(ranks))
    return found, first


def retrieve(question: str, indexes: Indexes, embed, model: str, reranker, dense_weight: float) -> list[RerankedResult]:
    """The five chunks the answer model would be shown (hybrid search, then reranking)."""
    return rerank(question, hybrid_search(indexes, question, embed, model, dense_weight, CANDIDATES), reranker)[:TOP_N]


def build_result(
    question: Question,
    groups: list[list[AnswerSpan]],
    sources: list[RerankedResult],
    threshold: float,
    answer=None,
    grades: Grades | None = None,
) -> QuestionResult:
    """Score one question. `answer` is None for a retrieval-only run."""
    best = sources[0].score if sources else None
    if answer is None:
        refused = best is None or best < threshold
        refusal = "low_retrieval" if refused else None
    else:
        refused = answer.declined
        refusal = answer.refusal.reason if answer.refusal else None
    found, first = find_evidence(groups, sources)
    answerable = bool(question.evidence)
    result = QuestionResult(
        question.id, question.category, question.split, answerable, refused, refusal, best,
        found, len(groups), first,
        answer_model=answer.reply.model if answer and answer.reply else "",
        context_chars=sum(len(s.chunk["text"]) for s in sources),
    )
    if answer is None:
        return result
    if answerable and refused:
        result.correctness = 0.0  # a false refusal is a wrong answer, not an unknown one
        result.judged = True
    if grades is None:
        return result
    result.judged = grades.error is None
    result.error = grades.error
    result.judge_model = grades.judge
    result.correctness = correctness(grades) if question.key_points else None
    result.contradiction = grades.contradiction
    result.faithfulness = faithfulness(grades)
    result.citation_accuracy = citation_accuracy(grades)
    result.claims = len(grades.claims)
    result.claims_ungrounded = sum(c.grounded == "unsupported" for c in grades.claims)
    result.uncited_claims = sum(not c.cited for c in grades.claims)
    result.details = {
        "claims": [
            {"claim": c.text, "cited": c.cited, "cited_verdict": c.cited_verdict, "grounded": c.grounded}
            for c in grades.claims
        ],
        "key_points": [{"point": p.text, "status": p.status} for p in grades.points],
        "note": grades.note,
        "judge_skipped": list(grades.skipped),
        "answer_skipped": list(answer.reply.skipped) if answer.reply else [],
    }
    return result


def out_of_requests(chat: Chat) -> bool:
    """Has every key used up its free requests for the day? Then going on is pointless."""
    ring = getattr(chat, "ring", None)
    return bool(ring and len(ring.exhausted) >= len(ring.clients))


def run_suite(
    questions: list[Question],
    groups: dict[str, list[list[AnswerSpan]]],
    indexes: Indexes,
    embed,
    model: str,
    reranker,
    chat: Chat | None,
    dense_weight: float,
    threshold: float,
    progress: Callable[[int, int, str], None] = lambda *_: None,
) -> tuple[list[QuestionResult], str | None]:
    """Score every question. Returns the results and why the run stopped early (None if it did not).

    `chat` None means a retrieval-only run: nothing is asked of the language model.
    """
    results: list[QuestionResult] = []
    for number, question in enumerate(questions, 1):
        progress(number, len(questions), question.id)
        if chat is None:
            sources = retrieve(question.question, indexes, embed, model, reranker, dense_weight)
            results.append(build_result(question, groups[question.id], sources, threshold))
            continue
        answer = answer_question(question.question, indexes, embed, model, reranker, chat, dense_weight, threshold)
        if answer.refusal and answer.refusal.reason == "unavailable":
            return results, answer.refusal.detail
        grades = None
        if not answer.declined:
            grades = judge_answer(answer, question, chat)
        results.append(build_result(question, groups[question.id], answer.sources, threshold, answer, grades))
        if grades and grades.error and out_of_requests(chat):
            return results, grades.error
    return results, None


# --- summaries ---


def _mean(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def _rate(flags: list[bool | None]) -> float | None:
    known = [f for f in flags if f is not None]
    return sum(known) / len(known) if known else None


def summarise(results: list[QuestionResult]) -> dict[str, dict]:
    """Averages for each category of answerable questions, all answerable ones together, and no-answer ones."""
    summary: dict[str, dict] = {}
    groups = {"answerable": [r for r in results if r.answerable]}
    for category in ANSWERABLE_CATEGORIES:
        groups[category] = [r for r in results if r.answerable and r.category == category]
    for name, rows in groups.items():
        if not rows:
            continue
        answered = [r for r in rows if not r.refused]
        summary[name] = {
            "questions": len(rows),
            "recall": _mean([r.recall for r in rows]),
            "all_evidence": _rate([r.groups_found == r.groups_total for r in rows]),
            "mrr": _mean([1 / r.first_rank if r.first_rank else 0.0 for r in rows]),
            "refused": sum(r.refused for r in rows),
            "correctness": _mean([r.correctness for r in rows]),
            "fully_correct": _rate([r.fully_correct for r in rows]),
            "contradictions": sum(bool(r.contradiction) for r in rows),
            "faithfulness": _mean([r.faithfulness for r in answered]),
            "citation_accuracy": _mean([r.citation_accuracy for r in answered]),
            "answers_with_ungrounded_claim": sum(r.claims_ungrounded > 0 for r in answered),
            # answers the judge left (partly) ungraded: unknown, so left out of the averages
            "ungraded": sum(r.error is not None or r.correctness is None for r in answered),
            "faithfulness_unknown": sum(r.claims > 0 and r.faithfulness is None for r in answered),
            "citation_unknown": sum(r.claims > r.uncited_claims and r.citation_accuracy is None for r in answered),
        }
    nones = [r for r in results if not r.answerable]
    if nones:
        summary["no-answer"] = {
            "questions": len(nones),
            "refused": sum(r.refused for r in nones),
            "answered": sum(not r.refused for r in nones),
            "best_score_max": max((r.best_score for r in nones if r.best_score is not None), default=None),
        }
    return summary
