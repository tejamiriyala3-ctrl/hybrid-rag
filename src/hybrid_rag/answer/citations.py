"""Reading which numbered blocks an answer cites, and whether it declined."""

import re
from dataclasses import dataclass

from .prompt import DECLINE

# Code in an answer holds square brackets too, such as `r.history[0]`. It is not a citation.
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1], [1][3] and [1, 3]


@dataclass(frozen=True)
class Citations:
    valid: list[int]  # numbers of blocks that exist, in order of first appearance
    invalid: list[int]  # numbers outside 1 to the number of blocks, including 0


def read_citations(text: str, blocks: int) -> Citations:
    prose = _CODE.sub(" ", text)
    seen: list[int] = []
    for group in _CITATION.findall(prose):
        for number in (int(n) for n in group.split(",")):
            if number not in seen:
                seen.append(number)
    return Citations(
        valid=[n for n in seen if 1 <= n <= blocks],
        invalid=[n for n in seen if not 1 <= n <= blocks],
    )


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def is_decline(text: str) -> bool:
    """Did the model say the documents do not hold the answer? Quotes and case are ignored."""
    return _letters(DECLINE) in _letters(text)
