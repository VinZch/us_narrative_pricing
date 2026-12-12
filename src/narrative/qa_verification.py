"""Pair analyst questions with subsequent management turns within the Q&A."""

import re

from narrative.economic_taxonomy import AI, classify, split_sentences


QUEST = re.compile(r"\?|\b(?:can you|could you|would you|how (?:much|many|do|does|did|will)|"
                  r"what (?:is|are|were|was|do|does|did|will)|tell us|talk about|help us understand)\b", re.I)
DEFER = re.compile(r"\b(?:too early to|will (?:share|disclose) more|"
                   r"(?:can't|cannot|won't|don't) (?:yet )?(?:disclose|comment|provide|quantify)|"
                   r"not (?:yet )?(?:disclosing|providing|breaking out|ready to share))\b", re.I)


def qa_pairs(turns, positive, negative):
    """Use one analyst turn as the denominator unit, and keep unanswered turns separate."""
    pairs = []
    active = None
    for turn in turns:
        if turn["section"] != "qa":
            continue
        role = turn["role"]
        text = (turn["text"] or "").strip()
        if role == "analyst":
            active = None
            if AI.search(text) and QUEST.search(text):
                active = {"question_turn": turn["i"], "question": text, "answers": []}
                pairs.append(active)
        elif role == "operator":
            active = None
        elif role == "management" and active is not None and text:
            active["answers"].append(text)
    rows = []
    for pair in pairs:
        answer = "\n\n".join(pair.pop("answers"))
        related = [answer[start:end] for start, end in split_sentences(answer)
                   if AI.search(answer[start:end])]
        labels = [classify(sentence, positive, negative) for sentence in related]
        verified = any(label["stage"] in {"pilot", "deployment", "realized"}
                       and label["evidence"] != "vague" for label in labels)
        deferred = any(DEFER.search(sentence) for sentence in related)
        if verified and deferred:
            quality = "partial_explicit_deferral"
        elif verified:
            quality = "evidenced_response"
        elif deferred:
            quality = "explicit_deferral"
        elif not answer:
            quality = "no_recorded_reply"
        elif related:
            quality = "related_low_evidence"
        else:
            quality = "unresolved_reference"
        rows.append({**pair, "answer": answer, "quality_proxy": quality,
                     "verified_proxy": int(verified), "evasion_proxy": int(deferred)})
    return rows
