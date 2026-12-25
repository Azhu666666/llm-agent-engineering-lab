"""Structured subject-attribute-value-line fact binding verifier for RAG hallucination checks.

Rather than trusting a citation solely because the cited line exists, this verifier
requires joint 4-tuple agreement across (subject, attribute, atomic value, source_line),
explicitly rejecting entity swaps, value hallucinations, and misattributed source lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SourceFact:
    subject: str
    attribute: str
    value: str
    source_line: int


@dataclass(frozen=True)
class CandidateFact:
    subject: str
    attribute: str
    value: str
    cited_line: int


def _norm(text: str) -> str:
    return " ".join(text.strip().lower().split())


def verify_candidate_facts(
    candidates: Sequence[CandidateFact],
    ground_truth_facts: Sequence[SourceFact],
) -> list[dict[str, object]]:
    """Verify each extracted candidate fact against parsed ground-truth source facts."""
    exact_set = {
        (_norm(f.subject), _norm(f.attribute), _norm(f.value), int(f.source_line))
        for f in ground_truth_facts
    }
    triple_to_lines: dict[tuple[str, str, str], set[int]] = {}
    line_to_subjects: dict[int, set[str]] = {}
    for f in ground_truth_facts:
        triple = (_norm(f.subject), _norm(f.attribute), _norm(f.value))
        triple_to_lines.setdefault(triple, set()).add(int(f.source_line))
        line_to_subjects.setdefault(int(f.source_line), set()).add(_norm(f.subject))

    verdicts: list[dict[str, object]] = []
    for cand in candidates:
        key = (_norm(cand.subject), _norm(cand.attribute), _norm(cand.value), int(cand.cited_line))
        if key in exact_set:
            verdicts.append({"verified": True, "reason": "exact_4tuple_match", "candidate": cand})
            continue

        triple = key[:3]
        if triple in triple_to_lines:
            verdicts.append(
                {
                    "verified": False,
                    "reason": "line_number_mismatch",
                    "expected_lines": sorted(triple_to_lines[triple]),
                    "candidate": cand,
                }
            )
            continue

        if int(cand.cited_line) in line_to_subjects and _norm(cand.subject) not in line_to_subjects[int(cand.cited_line)]:
            verdicts.append(
                {
                    "verified": False,
                    "reason": "subject_entity_mismatch_at_cited_line",
                    "candidate": cand,
                }
            )
            continue

        verdicts.append({"verified": False, "reason": "unverified_claim", "candidate": cand})
    return verdicts
