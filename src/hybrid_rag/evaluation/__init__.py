"""Measuring how well retrieval finds known answers. Phase 4 builds on this."""

from .questions import (
    AnswerSpan,
    Question,
    first_hit_rank,
    is_hit,
    load_questions,
    locate,
    summarise,
)

__all__ = [
    "AnswerSpan",
    "Question",
    "first_hit_rank",
    "is_hit",
    "load_questions",
    "locate",
    "summarise",
]
