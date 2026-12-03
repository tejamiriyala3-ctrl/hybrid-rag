"""Measuring the judge itself on hand-made cases whose right verdict is known.

Without this, "the judge said supported" means nothing. Two things are measured:
the citation verdicts (the most costly mistake is approving a claim the source
does not support, so it is counted separately) and the completeness marks.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from ..jsonl import read_jsonl
from ..llm import Chat, ChatError, ChatReply
from .confidence import completeness_score
from .verify import COMPLETENESS_RULES, VERDICTS, ask_judge, judge_chat, read_parts


@dataclass(frozen=True)
class JudgePair:
    id: str
    claim: str
    source: str
    expected: str  # one of VERDICTS


@dataclass(frozen=True)
class JudgeRow:
    pair: JudgePair
    verdict: str | None  # None: the judge gave no verdict for it


def load_pairs(path: Path) -> list[JudgePair]:
    pairs = []
    for row in read_jsonl(path):
        if row.get("expected") not in VERDICTS:
            raise ValueError(f"{row.get('id')}: expected must be one of {', '.join(VERDICTS)}")
        pairs.append(JudgePair(row["id"], row["claim"], row["source"], row["expected"]))
    if not pairs:
        raise ValueError(f"{path} has no pairs")
    return pairs


def run_judge_test(pairs: list[JudgePair], chat: Chat) -> tuple[list[JudgeRow], ChatReply]:
    """One request for all the pairs, the same way answers are judged."""
    judgement, reply = ask_judge(judge_chat(chat), [(pair.claim, pair.source) for pair in pairs])
    rows = [JudgeRow(pair, judgement.verdicts.get(number, (None, ""))[0]) for number, pair in enumerate(pairs, 1)]
    return rows, reply


def print_judge_test(rows: list[JudgeRow], reply: ChatReply) -> None:
    print(f"{'pair':<6}{'expected':<13}{'judge said':<13}")
    for row in rows:
        mark = "" if row.verdict == row.pair.expected else "   <- differs"
        print(f"{row.pair.id:<6}{row.pair.expected:<13}{row.verdict or 'nothing':<13}{mark}")
    right = sum(row.verdict == row.pair.expected for row in rows)
    false_accepts = [r for r in rows if r.pair.expected != "supported" and r.verdict == "supported"]
    missed = [r for r in rows if r.pair.expected == "supported" and r.verdict not in ("supported", "partial")]
    print(f"\nright verdict on {right} of {len(rows)} pairs (judge: {reply.model})")
    print(f"approved a claim that is not fully supported: {len(false_accepts)}"
          + (f" ({', '.join(r.pair.id for r in false_accepts)})" if false_accepts else ""))
    print(f"rejected a claim that is supported: {len(missed)}"
          + (f" ({', '.join(r.pair.id for r in missed)})" if missed else ""))
    print("Eight pairs show a rough picture only: one more or fewer right changes the percentage a lot.")


# --- completeness ---

CATEGORIES = ("complete", "partial", "none")

COMPLETENESS_TEST_SYSTEM = COMPLETENESS_RULES + """

Below are numbered cases, each with a question and an answer. Reply with only a JSON list, one item for each case, like:
[{"case": 1, "parts": [{"part": "what the question asks", "status": "addressed"}]}]
The status must be exactly addressed, partial or missing."""


@dataclass(frozen=True)
class CompletenessCase:
    id: str
    question: str
    answer: str
    expected: str  # one of CATEGORIES


@dataclass(frozen=True)
class CompletenessRow:
    case: CompletenessCase
    score: float | None  # the completeness the judge's marks give, None if it gave none

    @property
    def got(self) -> str | None:
        if self.score is None:
            return None
        return "complete" if self.score >= 1 else "none" if self.score <= 0 else "partial"


def load_cases(path: Path) -> list[CompletenessCase]:
    cases = []
    for row in read_jsonl(path):
        if row.get("expected") not in CATEGORIES:
            raise ValueError(f"{row.get('id')}: expected must be one of {', '.join(CATEGORIES)}")
        cases.append(CompletenessCase(row["id"], row["question"], row["answer"], row["expected"]))
    if not cases:
        raise ValueError(f"{path} has no cases")
    return cases


def _read_cases(text: str) -> dict[int, list[tuple[str, str]]] | None:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        items = json.loads(text[start : end + 1])
    except ValueError:
        return None
    found: dict[int, list[tuple[str, str]]] = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("case"), int):
            parts = read_parts(item.get("parts"))
            if parts:
                found.setdefault(item["case"], parts)
    return found


def run_completeness_test(cases: list[CompletenessCase], chat: Chat) -> tuple[list[CompletenessRow], ChatReply]:
    """One request for all the cases. A reply that cannot be read is asked for once more."""
    body = "\n\n".join(
        f"Case {number}\nQuestion: {case.question}\nAnswer:\n{case.answer}" for number, case in enumerate(cases, 1)
    )
    messages = [{"role": "system", "content": COMPLETENESS_TEST_SYSTEM}, {"role": "user", "content": body}]
    chat = judge_chat(chat)
    reply = chat(messages)
    found = _read_cases(reply.text)
    if found is None:
        messages[1] = {**messages[1], "content": body + "\n\nReply with only the JSON list."}
        reply = chat(messages)
        found = _read_cases(reply.text)
    if found is None:
        raise ChatError(f"the judge ({reply.model}) did not reply with a readable list of marks")
    rows = [
        CompletenessRow(case, completeness_score(found[number]) if number in found else None)
        for number, case in enumerate(cases, 1)
    ]
    return rows, reply


def print_completeness_test(rows: list[CompletenessRow], reply: ChatReply) -> None:
    print(f"{'case':<6}{'expected':<13}{'judge said':<13}{'completeness':>13}")
    for row in rows:
        mark = "" if row.got == row.case.expected else "   <- differs"
        score = f"{row.score:.2f}" if row.score is not None else "-"
        print(f"{row.case.id:<6}{row.case.expected:<13}{row.got or 'nothing':<13}{score:>13}{mark}")
    right = sum(row.got == row.case.expected for row in rows)
    print(f"\nright category on {right} of {len(rows)} cases (judge: {reply.model})")
    print("Four cases show a rough picture only.")
