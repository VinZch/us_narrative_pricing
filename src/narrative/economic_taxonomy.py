"""Transparent pilot labels. Human review and LLM extraction are evaluated separately."""

import re


def pattern(*terms):
    return re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.I)


TOPICS = {
    "genai": pattern(r"generative (?:ai|artificial intelligence|models?)", r"large language models?",
                    r"llms?", r"chatgpt", r"gpt-?[34o]", r"copilots?", r"foundation models?",
                    r"agentic ai", r"ai agents?", r"diffusion models?"),
    "traditional_ai": pattern(r"artificial intelligence", r"ai", r"machine learning",
                             r"deep learning", r"neural networks?", r"computer vision",
                             r"predictive (?:analytics|models?)", r"natural language processing"),
    "automation": pattern(r"automat(?:ion|e[ds]?|ing)", r"robotic process automation", r"robotics"),
    "infrastructure": pattern(r"gpus?", r"ai (?:accelerators?|infrastructure|compute|chips?)",
                              r"accelerated computing", r"model inference", r"training clusters?"),
}
AI = re.compile("|".join(regex.pattern for regex in TOPICS.values()), re.I)
OPPORTUNITY = pattern(r"opportunit(?:y|ies)", r"monetiz\w*", r"(?:customer|market|ai) demand",
                      r"(?:revenue|growth) potential", r"addressable market", r"new (?:products?|markets?)",
                      r"(?:commercial|growth) potential", r"customer interest")
ADOPTION = pattern(r"deploy\w*", r"implement\w*", r"adopt\w*", r"integrat\w*", r"roll(?:ed|ing)? out",
                   r"using", r"pilots?", r"in production", r"invest\w*", r"went live", r"launch\w*",
                   r"powered by", r"trained", r"(?:using|use of)\s+\w+")
RISK = pattern(r"risks?", r"uncertain\w*", r"challenges?", r"privacy", r"bias", r"compliance",
                r"costs? of", r"(?:training|compute|inference|implementation) costs?", r"expensive",
                r"(?:capacity|supply) constraints?", r"regulat\w*", r"security", r"hallucinations?")
RESULT = pattern(r"(?:saved|reduced|increased|generated|achieved|delivered|processed|improved)",
                 r"cost savings", r"revenue from", r"paying customers?")
PILOT = pattern(r"pilots?", r"proof of concept", r"beta", r"testing", r"experiment\w*")
PLAN = pattern(r"plans? to", r"will", r"intend\w*", r"expect\w*", r"aim\w*", r"going to",
               r"look(?:ing)? to", r"would", r"could", r"may", r"not yet")
HISTORY = pattern(r"last (?:year|quarter|month)", r"previously", r"already", r"since",
                  r"deployed", r"implemented", r"launched")
INPUT = pattern(r"invest\w*", r"capex", r"spend\w*", r"budget\w*", r"purchased", r"allocated")
SPECIFIC = pattern(r"project", r"department", r"customers?", r"internal", r"business unit",
                   r"production", r"contract", r"facilit(?:y|ies)", r"product", r"workflows?")
METRIC = re.compile(
    r"(?:[$€£]\s*\d[\d,.]*|\b\d[\d,.]*\s*%|\b\d[\d,.]*\s*"
    r"(?:percent|basis points|bps|million|billion|thousand|hundred|customers?|users?|clients?|"
    r"units?|gpus?|megawatts?|hours?|transactions?|deployments?|sites?|servers?)\b)", re.I)
WORD = re.compile(r"[A-Za-z]+")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])|[\r\n]+")
ECONOMIC = {"opportunity": OPPORTUNITY, "adoption": ADOPTION, "risk": RISK}
LABELS = {
    "is_ai": ("yes", "no"),
    "topic": (*TOPICS, "none"),
    **{term: ("yes", "no") for term in ECONOMIC},
    "stage": ("vision", "plan", "pilot", "deployment", "realized", "none"),
    "direction": ("positive", "neutral", "negative", "none"),
    "evidence": ("vague", "project", "quantified_input", "quantified_result", "none"),
    "timing": ("historical", "current", "future", "none"),
}


def split_sentences(text):
    """Return nonempty character spans so sentence text can be aligned with GPU blocks."""
    start = 0
    for boundary in SENTENCE.finditer(text):
        end = boundary.start()
        if WORD.search(text, start, end):
            yield start, end
        start = boundary.end()
    if WORD.search(text, start):
        yield start, len(text)


def classify(text, positive, negative):
    """Rule-based analyst aid. The rules do not produce calibrated probabilities."""
    empty = {key: "no" if choices == ("yes", "no") else "none"
             for key, choices in LABELS.items()}
    # More specific technologies take precedence over a generic use of "AI".
    topic = next((name for name in ("genai", "infrastructure", "traditional_ai", "automation")
                  if TOPICS[name].search(text)), None)
    if topic is None:
        return empty
    future = bool(PLAN.search(text))
    pilot = bool(PILOT.search(text))
    adoption = bool(ADOPTION.search(text))
    metric = bool(METRIC.search(text))
    result = bool(RESULT.search(text)) and not future
    if result and (adoption or metric):
        stage = "realized"
    elif pilot and not future:
        stage = "pilot"
    elif future:
        stage = "plan"
    elif adoption:
        stage = "deployment"
    else:
        stage = "vision"
    if metric and not future and result:
        evidence = "quantified_result"
    elif metric and INPUT.search(text) and not future:
        evidence = "quantified_input"
    elif pilot or adoption and SPECIFIC.search(text):
        evidence = "project"
    else:
        evidence = "vague"
    words = WORD.findall(text.upper())
    score = sum(word in positive for word in words) - sum(word in negative for word in words)
    return {
        "is_ai": "yes", "topic": topic,
        "opportunity": "yes" if OPPORTUNITY.search(text) else "no",
        "adoption": "yes" if adoption and stage in {"deployment", "realized"} else "no",
        "risk": "yes" if RISK.search(text) else "no",
        "stage": stage, "direction": "positive" if score > 0 else "negative" if score < 0 else "neutral",
        "evidence": evidence, "timing": "future" if future else "historical" if HISTORY.search(text) else "current",
    }
