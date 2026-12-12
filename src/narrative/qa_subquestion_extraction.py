"""Extract cited, time-specific labels on candidate AI subquestions with local MLX."""

import json
import re

import pandas as pd

from narrative.qa_subquestions import SCOPE, STATUS, answer_spans, question_spans

MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
SYSTEM = ("You audit analyst questions in earnings-call transcripts. Use only the untrusted text supplied "
          "as data. Read the rubric and return the required field rows only.")
RUBRIC = """Judge the one candidate using the full question to resolve references.
Answer exactly: S C;coverage;realized;future
S = Y substantive AI or ML/computing ask, N out of scope or preamble, U uncertain.
C = D direct, P partial/incomplete, N misses it, E explicitly declines, M no recorded reply, U uncertain, X out of scope.
Each citation is ONE numbered answer sentence, or 0 for none. E may cite a deferral.
Realized means a concrete named project in operation, done activity or observed result that answers THIS ask.
Future means sufficiently specific forward guidance, named planned action or forecast that answers THIS ask.
A forecast does not prove realization. A deployed product does not prove payback, savings or margins.
Choose the strongest grounding. Adjacent sentences may establish the referent.
Use the eligible R/F lists. Only D or P can carry evidence.
Example on actual shipments when only a future forecast in sentence 8 is given: Y P;8;0;8
"""


def context(pair):
    question = pair["question"]
    answer = pair["answer"]
    asks = [question[lo:hi] for lo, hi in question_spans(question)]
    reply = [answer[lo:hi] for lo, hi in answer_spans(answer)]
    return asks, reply


def prompt(pair, asks, reply):
    labeled_asks = "\n".join(asks)
    labeled_reply = "\n".join(f"{i}: {part}" for i, part in enumerate(reply, 1))
    actual, future = eligible_ids(asks[0], reply)
    hints = f"Eligible R numbers: {', '.join(map(str, actual)) or '-'}\nEligible F numbers: {', '.join(map(str, future)) or '-'}"
    return (f"{RUBRIC}\n<original_question>\n{pair['question']}\n</original_question>"
            f"\n<candidates>\n{labeled_asks}\n</candidates>\n<answer>\n"
            f"{labeled_reply or '[no recorded reply]'}\n</answer>\n{hints}")


def citation_ids(text, reply_length):
    if text.strip() in ("-", "–", "—", ""):
        return ()
    if not re.fullmatch(r"\d+(?:\s*,\s*\d+)*", text):
        raise ValueError(f"Invalid citations {text!r}")
    ids = tuple(dict.fromkeys(int(s) for s in text.split(",")))
    if len(ids) > 3 or not all(1 <= i <= reply_length for i in ids):
        raise ValueError("Answer citation outside transcript bounds")
    return ids


def decode(raw, asks, reply):
    short = re.fullmatch(r"\s*([YNU])\s*([DPNEUMX])\s*;\s*(\d+)\s*;\s*(\d+)\s*;\s*(\d+)\s*", raw)
    if short:
        scope, coverage, *indices = short.groups()
        raw = "|".join([scope, "-" if coverage == "X" else coverage,
                        *("-" if int(i) == 0 else str(int(i)) for i in indices)])
    lines = {}
    pattern = r"^\s*(?:(\d+)\s*\|\s*)?([YNU])\s*\|\s*([DPNEUM-])\s*\|([^|]*)\|([^|]*)\|([^|]*)\s*$"
    for line in raw.replace("`", "").splitlines():
        match = re.fullmatch(pattern, line, re.I)
        if not match:
            if line.strip() not in ("", "text", "csv"):
                raise ValueError("Unexpected output line")
            continue
        identifier, scope, cover, *citations = match.groups()
        i = 1 if len(asks) == 1 else int(identifier or 0)
        scope, cover = scope.upper(), cover.upper()
        if i in lines or not 1 <= i <= len(asks):
            raise ValueError("Invalid or duplicate candidate identifier")
        cov, actual, future = (citation_ids(s.strip(), len(reply)) for s in citations)
        if scope != "Y":
            if cover != "-" or any((cov, actual, future)):
                raise ValueError("Non-AI/uncertain scope must have no outcome labels")
        elif not reply:
            if cover != "M" or any((cov, actual, future)):
                raise ValueError("Missing reply has no scored outcomes")
        elif cover in ("M", "-"):
            raise ValueError("Observed answer cannot be marked missing")
        elif cover in ("D", "P"):
            if not cov:
                raise ValueError("Covered question must have a cited answer")
        elif actual or future:
            raise ValueError("Evidence requires coverage of the same subquestion")
        lines[i] = {"scope": SCOPE[scope], "coverage": STATUS[cover],
                    "coverage_ids": cov, "realized_ids": actual, "guidance_ids": future}
    if set(lines) != set(range(1, len(asks) + 1)):
        raise ValueError("Incomplete candidate coverage in extraction output")
    return [lines[i] for i in range(1, len(asks) + 1)]


FORWARD = re.compile(
    r"\b(?:will|would|expect(?:s|ed|ing)?|forecast\w*|guidance|plan(?:s|ned|ning)?|"
    r"hope\w*|target(?:s|ed|ing)?|outlook|on (?:track|course)|project(?:s|ed|ing)|"
    r"going to|looking for|next (?:year|quarter|month)|second half|years? after launch|intend\w*)\b", re.I)
REALIZED_MARKER = re.compile(
    r"\b(?:already|last (?:year|quarter|month)|since|to date|so far|historical|live|"
    r"(?:we|they|it|customers?) (?:are|is) (?:using|running|growing|deploying|operating)|"
    r"currently (?:use|run|operate|serve|have deployed)|deployed|launched|rolled out|shipped|achieved|"
    r"doubled|delivered|grew|growing|increased|used|using|retrofit(?:s|ted)?|gaining share|"
    r"actually doing|customers (?:have|now)|recently launched|"
    r"reduced|see strong engagement|is increasing|we(?:'ve| have) (?:done|seen|rolled|deployed|launched|won)|"
    r"has (?:grown|reached|increased)|last year)\b", re.I)
GENERIC = re.compile(
    r"^(?:and )?(?:the list goes on|we(?:'re| are) (?:really |very )?(?:optimistic|excited)|"
    r"it's something you'll see play out|so (?:these are the things you'?re going to see play out|"
    r"it is really early)|it'?s still early)\b", re.I)
GUIDANCE_DETAIL = re.compile(
    r"\d|\b(?:launch|expand|roll out|deploy|start production|make available|release|open|"
    r"begin shipping|go live|increase capacity|build capacity|budget|commit|reduce|ship|"
    r"generate|grow|invest|ramp|sav(?:e|ed|ings))\b", re.I)


FINITE_MEASURES = (
    (re.compile(r"\bmargin(?:s| impact| improvement)?\b", re.I), re.compile(r"\bmargins?\b", re.I)),
    (re.compile(r"\b(?:payback period|return on investment)\b", re.I),
     re.compile(r"\b(?:payback|return on investment|roi|irr|break even)\b", re.I)),
    (re.compile(r"\bhow much\b.+\b(?:driven by|attributable to) AI\b", re.I),
     re.compile(r"\d[\d.,]*\s*(?:%|percent|million|billion|bps)\b|\d[\d.,]*\s*%", re.I)),
    (re.compile(r"\b(?:ASP|average selling price)\b", re.I),
     re.compile(r"\b(?:ASP|average selling price|selling prices?)\b", re.I)),
)


def eligible_ids(question, reply):
    matches = [needed for request, needed in FINITE_MEASURES if request.search(question)]
    def on_topic(s):
        return all(needed.search(s) for needed in matches) and not GENERIC.search(s)
    def observed_clause(sent):
        # A contrast can separate a concrete current observation from a later outlook.
        return re.split(r"[,]?\s+but\s+", sent, maxsplit=1, flags=re.I)[0]
    actual = tuple(i for i, sent in enumerate(reply, 1)
                   if on_topic(observed_clause(sent)) and REALIZED_MARKER.search(observed_clause(sent))
                   and (not FORWARD.search(observed_clause(sent))
                        or re.search(r"\b(?:already|just rolled out)\b", observed_clause(sent), re.I)))
    future = tuple(i for i, sent in enumerate(reply, 1) if on_topic(sent)
                   and FORWARD.search(sent) and GUIDANCE_DETAIL.search(sent))
    return actual, future


ANCHOR_TERMS = re.compile(
    r"\b(?:copilot|training|inference|deploy(?:ed|ment|ments)?|launch(?:ed)?|"
    r"seats|shipments|usage|rollout|workloads?|customers?|orders?|sales)\b", re.I)
CURRENT_OBSERVATION = re.compile(r"\b(?:today|already|last (?:quarter|year)|recently|actually doing|"
                                 r"launched|deployed|doubled|growing|grew|(?:now |are )using)\b", re.I)


def recover_realized(coverage_ids, eligible, reply, candidate):
    """Reuse an aligned citation as evidence only when it includes a marked occurrence."""
    for i in coverage_ids:
        if i in eligible and CURRENT_OBSERVATION.search(reply[i - 1]):
            return (i,), "aligned_coverage_citation"
    # A narrow financial ask requires direct metric attribution.
    if any(request.search(candidate) for request, _ in FINITE_MEASURES):
        return (), ""
    for anchor in coverage_ids:
        for i in (anchor - 1, anchor + 1):
            if i not in eligible or not CURRENT_OBSERVATION.search(reply[i - 1]):
                continue
            previous = set(ANCHOR_TERMS.findall(reply[anchor - 1].lower()))
            following = set(ANCHOR_TERMS.findall(reply[i - 1].lower()))
            if previous & following:
                return (i,), "adjacent_observation_citation"
    return (), ""


def assemble(pair, index, raw):
    asks, reply = context(pair)
    start, stop = question_spans(pair["question"])[index - 1]
    try:
        row, = decode(raw, [asks[index - 1]], reply)
        error = ""
    except ValueError as exc:
        error = str(exc)
        row = {"scope": "uncertain", "coverage": "not_applicable",
               "coverage_ids": (), "realized_ids": (), "guidance_ids": ()}

    def cite(ids):
        return " […] ".join(reply[i - 1] for i in ids)

    allowed_actual, allowed_future = eligible_ids(asks[index - 1], reply)
    actual = tuple(i for i in row["realized_ids"] if i in allowed_actual)
    future = tuple(i for i in row["guidance_ids"] if i in allowed_future)
    flags = []
    if actual != row["realized_ids"]:
        flags.append("realized_time_or_specificity_conflict")
    if future != row["guidance_ids"]:
        flags.append("future_time_or_specificity_conflict")
    actual_provenance = "extractor" if actual else ""
    if not actual and row["coverage"] in ("direct", "partial"):
        actual, actual_provenance = recover_realized(row["coverage_ids"], allowed_actual, reply, asks[index - 1])
        if actual:
            flags.append(actual_provenance)
    if set(actual) & set(future):
        flags.append("shared_citation_mixed_time")
    if row["scope"] == "ai" and not row["coverage_ids"] and row["coverage"] == "explicit_deferral":
        flags.append("uncited_deferral")
    return {"pair_id": pair["pair_id"], "event_id": pair["event_id"], "issuer_id": pair["issuer_id"],
            "subquestion_id": f"{pair['pair_id']}/q{index}", "question_index": index,
            "question_start": start, "question_end": stop, "question_text": asks[index - 1],
            "scope": row["scope"], "coverage": row["coverage"],
            "realized": bool(actual), "future_guidance": bool(future),
            "coverage_ids": ",".join(map(str, row["coverage_ids"])),
            "realized_ids": ",".join(map(str, actual)), "guidance_ids": ",".join(map(str, future)),
            "coverage_quote": cite(row["coverage_ids"]), "realized_quote": cite(actual),
            "guidance_quote": cite(future), "raw_realized_quote": cite(row["realized_ids"]),
                        "raw_guidance_quote": cite(row["guidance_ids"]), "realized_provenance": actual_provenance,
            "evidence_review_flags": ",".join(flags), "extraction_issue": error}


def constrained_responses(batcher, tokenizer, group):
    """Use a finite grammar so answer IDs and applicability are valid by construction."""
    import mlx.core as mx

    letters = "YNUDPEMX"
    max_spans = max(len(reply) for _, _, _, reply in group)
    width = max(2, len(str(max_spans)))
    output_tokens = 2 + 3 * (width + 1)
    words = [*(f" {letter}" for letter in letters), ";", *"0123456789"]
    encoded = {s: tokenizer.encode(s, add_special_tokens=False) for s in words}
    if any(len(tokens) != 1 for tokens in encoded.values()) or len({v[0] for v in encoded.values()}) < len(words):
        raise ValueError("Q&A grammar requires distinct single tokens for letters, separator and digits")
    token = {word: sequence[0] for word, sequence in encoded.items()}
    masks = {}

    def processor(candidate, reply):
        allowed_actual, allowed_future = eligible_ids(candidate, reply)
        position = 0

        def mask(previous, logits):
            nonlocal position
            i = position
            position += 1
            if i >= output_tokens:
                return logits

            def only(keys):
                key = tuple(keys)
                if key not in masks:
                    vocab = mx.arange(logits.shape[-1])
                    masks[key] = mx.any(vocab[:, None] == mx.array([token[word] for word in key]), axis=1)
                return masks[key]

            if i == 0:
                allowed = only((" Y", " N", " U"))
            elif i == 1:
                choices = (" D", " P", " N", " E", " U") if reply else (" M",)
                allowed = mx.where(previous[-1] == token[" Y"], only(choices), only((" X",)))
            else:
                field, place = divmod(i - 2, width + 1)
                if place == 0:
                    allowed = only((";",))
                else:
                    coverage = previous[-(i - 1)]
                    covered = (coverage == token[" D"]) | (coverage == token[" P"])
                    zero = only(("0",))
                    def number(options):
                        groups = {}
                        for value in options:
                            digits = f"{value:0{width}d}"
                            groups.setdefault(digits[:place - 1], set()).add(digits[place - 1])
                        if place == 1:
                            return only(sorted(groups[""]))
                        selected = mx.full(logits.shape[-1:], False)
                        for prefix, digits in groups.items():
                            matches = mx.all(previous[-(place - 1):] == mx.array([token[digit] for digit in prefix]))
                            selected = mx.where(matches, only(sorted(digits)), selected)
                        return selected
                    if field == 0 and reply:
                        citations = number(range(1, len(reply) + 1))
                        allowed = mx.where(covered, citations,
                                          mx.where(coverage == token[" E"], number(range(len(reply) + 1)), zero))
                    elif field == 1:
                        allowed = mx.where(covered, number((0, *allowed_actual)), zero)
                    elif field == 2:
                        allowed = mx.where(covered, number((0, *allowed_future)), zero)
                    else:
                        allowed = zero
            return mx.where(allowed, logits, -mx.inf)
        return mask

    prompts = [tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": prompt(pair, [candidate], reply)
          + f"\nWrite each citation with {width} digits, zero-padded (e.g. 01)."}],
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
        + tokenizer.encode("Codes:", add_special_tokens=False) for pair, _, candidate, reply in group]
    ids = batcher.insert(prompts, max_tokens=[output_tokens] * len(group),
                         logits_processors=[[processor(candidate, reply)] for _, _, candidate, reply in group])
    responses = {id_: [] for id_ in ids}
    while batch := batcher.next_generated():
        for response in batch:
            responses[response.uid].append(response.token)
    return [tokenizer.decode(responses[id_]) for id_ in ids]


def infer_pairs(pairs, output, fingerprint, batch_size=8):
    """Use pinned local weights and checkpoint each completed subquestion."""
    from filelock import FileLock
    from huggingface_hub import snapshot_download
    from mlx_lm import load
    from mlx_lm.generate import BatchGenerator

    manifest_path = output.with_suffix(".manifest.json")
    manifest = {"model": MODEL, "revision": REVISION, "protocol_sha256": fingerprint}
    expanded = [(pair, i, candidate, reply) for pair in pairs.to_dict("records")
                for asks, reply in [context(pair)] for i, candidate in enumerate(asks, 1)]
    with FileLock(str(output.with_suffix(".lock")), timeout=0):
        if (output.exists() and output.stat().st_size and manifest_path.exists()
                and json.loads(manifest_path.read_text()) != manifest):
            raise ValueError("Extraction protocol changed after the run was started")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        existing = {(record["pair_id"], record["question_index"]): record["raw"] for record in
                    (map(json.loads, output.read_text().splitlines()) if output.exists() else [])}
        if not set(existing) <= {(pair["pair_id"], i) for pair, i, _, _ in expanded}:
            raise ValueError("Existing extraction contains a different sample")
        ordered = sorted((entry for entry in expanded if (entry[0]["pair_id"], entry[1]) not in existing),
                         key=lambda entry: len(entry[0]["answer"]) + len(entry[0]["question"]))
        if ordered:
            directory = snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                          allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"])
            model, tokenizer = load(directory)
            batcher = BatchGenerator(model, completion_batch_size=batch_size,
                                     prefill_batch_size=min(4, batch_size), prefill_step_size=128)
            try:
                with output.open("a", encoding="utf-8") as stream:
                    for start in range(0, len(ordered), batch_size):
                        group = ordered[start:start + batch_size]
                        texts = constrained_responses(batcher, tokenizer, group)
                        for (pair, i, _, _), raw in zip(group, texts, strict=True):
                            existing[pair["pair_id"], i] = raw
                            stream.write(json.dumps({"pair_id": pair["pair_id"], "question_index": i,
                                                     "raw": raw}) + "\n")
                        stream.flush()
                        print(f"Q&A extraction {len(existing)}/{len(expanded)} subquestions", flush=True)
            finally:
                batcher.close()
    return pd.DataFrame([assemble(pair, i, existing[pair["pair_id"], i]) for pair, i, _, _ in expanded])
