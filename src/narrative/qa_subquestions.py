"""Source-aligned subquestions and call-level coverage, evidence and guidance rates."""

import re

import numpy as np
import pandas as pd

from narrative.economic_taxonomy import split_sentences


# Split coordinated requests, while keeping alternatives with the same predicate together.
COORDINATED_REQUEST = re.compile(
    r"\s+(?=(?:and\s+(?:then\s+)?|or\s+|also\s+)?"
    r"(?:how\s+(?:do|does|is|are|should|can|could|much|many|has|have|will|would)|"
    r"what\s+(?:is|are|was|were|do|does|did|can|could|should|would|will)|"
    r"where\s+(?:is|are|do|does|did|can|could|will|would)|"
    r"when\s+(?:is|are|do|does|did|can|could|will|would)|"
    r"could\s+you|can\s+you|would\s+you|are\s+you|do\s+you|is\s+there|"
    r"any\s+way\s+to\s+quantify)\b)",
    re.I,
)
REQUEST = re.compile(
    r"\?|\b(?:wanted\s+to\s+ask|wondering|curious|could\s+you|can\s+you|would\s+you|"
    r"help\s+us\s+understand|can\s+we\s+get|any\s+(?:way\s+to\s+quantify|color|thoughts|sense)|"
    r"first[,:]|second[,:]|how\s+(?:do|does|is|are|should|can|could|much|many|has|have|will|would)|"
    r"what\s+(?:is|are|was|were|do|does|did|can|could|should|would|will))\b",
    re.I,
)
ADDITIONAL_ASK = re.compile(
    r"\s*,?\s+(?=and\s+(?:kind of\s+)?(?:the\s+)?"
    r"(?:payback period|return on investment|time to market|margin impact|capital spend)\b)", re.I)
REQUEST_SCAFFOLD = re.compile(r"\b(?:talk about|understand|quantify|explain|think about|know)\s*$", re.I)
GENERIC_REQUEST = re.compile(
    r"^(?:so,?\s+)?(?:any color you can provide|i wanted to ask a little bit more.+maybe (?:two|three) parts)",
    re.I)
MODERATOR = re.compile(
    r"^(?:we(?:'ll| will) (?:do|take) (?:one more|the next|our next) question|"
    r"(?:our|the) next question (?:comes|is) from)\b", re.I)
STATUS = {
    "D": "direct", "P": "partial", "N": "uncovered", "E": "explicit_deferral",
    "M": "no_recorded_reply", "U": "uncertain", "-": "not_applicable",
}
SCOPE = {"Y": "ai", "N": "outside_ai", "U": "uncertain"}
OUTCOMES = ("coverage_rate", "realized_evidence_rate", "future_guidance_rate")


def question_spans(text):
    """Index candidate asks by exact character spans in an analyst turn."""
    requests = []
    for low, high in split_sentences(text):
        sentence = text[low:high]
        if not REQUEST.search(sentence) or GENERIC_REQUEST.match(sentence.strip()):
            continue
        cuts = [0]
        for boundary in COORDINATED_REQUEST.finditer(sentence):
            left = sentence[cuts[-1]:boundary.start()]
            right = sentence[boundary.end():]
            if (REQUEST.search(left) and REQUEST.search(right) and len(left.split()) >= 5
                    and not REQUEST_SCAFFOLD.search(left)):
                cuts.append(boundary.end())
        additions = [m.end() for m in ADDITIONAL_ASK.finditer(sentence)
                     if len(sentence[m.end():].split()) >= 3]
        cuts = sorted(set([*cuts, *additions, len(sentence)]))
        for start, end in zip(cuts, cuts[1:]):
            request = sentence[start:end]
            trimmed = request.strip()
            if trimmed:
                a = low + start + len(request) - len(request.lstrip())
                requests.append((a, a + len(trimmed)))
    # Preserve a candidate for uncommon request wording for semantic adjudication.
    return requests or ([(0, len(text))] if text.strip() else [])


def answer_spans(text):
    return [(lo, hi) for lo, hi in split_sentences(text) if not MODERATOR.match(text[lo:hi].strip())]


def aggregate_calls(subquestions):
    """Use observed replies among AI subquestions with resolved coverage as denominator."""
    frame = subquestions.copy()
    ai = frame.scope.eq("ai")
    observed = ai & frame.coverage.ne("no_recorded_reply")
    known = observed & ~frame.coverage.isin(["uncertain", "not_applicable"])
    covered = known & frame.coverage.isin(["direct", "partial"])
    frame = frame.assign(
        n_candidates=1, n_ai=ai, n_scope_uncertain=frame.scope.eq("uncertain"),
        n_ai_answered=observed, n_ai_scored=known,
        n_coverage_uncertain=observed & ~known, n_covered=covered,
        n_direct=known & frame.coverage.eq("direct"),
        n_deferred=known & frame.coverage.eq("explicit_deferral"),
        n_realized=covered & frame.realized, n_future=covered & frame.future_guidance,
    )
    counts = frame.groupby("event_id", sort=True)[[name for name in frame if name.startswith("n_")]].sum()
    denominator = counts.n_ai_scored.replace(0, np.nan)
    return counts.assign(
        coverage_rate=counts.n_covered / denominator,
        realized_evidence_rate=counts.n_realized / denominator,
        future_guidance_rate=counts.n_future / denominator,
        observable_reply_rate=counts.n_ai_answered / counts.n_ai.replace(0, np.nan),
        no_detected_ai_subquestion=counts.n_ai.eq(0) & counts.n_scope_uncertain.eq(0),
    ).reset_index()
