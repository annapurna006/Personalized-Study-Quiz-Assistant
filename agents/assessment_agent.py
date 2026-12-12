"""AGENT 3 - ASSESSMENT AGENT
Receives study notes + retrieved evidence from the Tutor Agent, writes four-option MCQs,
then VERIFIES every question against the evidence. Unsupported questions are rejected and
flagged for human review; missing/contradictory evidence is flagged too."""
import random
import re

from agents import llm
from agents.agent_state import AgentState
from config import settings
from rag import vector_store
from rag.citations import citations_for
from rag.text_utils import coverage, split_sentences

LETTERS = "ABCD"
DEF_RE = re.compile(r"^(?:(?:A|An|The)\s+)?(?P<term>[A-Za-z][A-Za-z0-9\- ]{1,40}?)\s+(?:is|are)\s+(?:a|an|the)\s+(?P<defn>.{20,})$")
BAD_TERM_START = {"this", "these", "it", "that", "there", "each", "when", "if", "its", "their"}
FRAME_RE = re.compile(r"Which term is described by the following statement\??|Complete the statement:", re.I)
NUM_RE = r"\d+(?:\.\d+)?%?"


# ------------------------------------------------------------------ generation helpers
def _definition(sentence: str):
    m = DEF_RE.match(sentence.strip().rstrip("."))
    if not m:
        return None
    term, defn = m.group("term").strip(), m.group("defn").strip()
    if len(term.split()) > 4 or term.split()[0].lower() in BAD_TERM_START or term.lower() in defn.lower():
        return None
    return term[0].upper() + term[1:], defn


def _term_pool() -> list[str]:
    pool = {}
    for c in vector_store.list_chunks(doc_type="material"):
        for s in split_sentences(c["text"]):
            d = _definition(s)
            if d:
                pool[d[0].lower()] = d[0]
    return list(pool.values())


def _numeric_distractors(num: str, rng: random.Random) -> list[str]:
    pct = num.endswith("%")
    val = float(num.rstrip("%"))
    is_int = val == int(val)
    cands = {val * 2, val / 2 if not is_int else max(1, val // 2), val + 10, val + 1, val - 1, val - 10}
    cands = [c for c in cands if c > 0 and c != val]
    rng.shuffle(cands)
    fmt = lambda c: (f"{int(c)}" if is_int else f"{c:g}") + ("%" if pct else "")
    return [fmt(c) for c in cands[:3]]


def _mk(qid, topic, stem, correct, distractors, explanation, eid, origin, rng):
    opts = [correct] + distractors[:3]
    rng.shuffle(opts)
    return {"id": qid, "topic": topic, "question": stem, "options": dict(zip(LETTERS, opts)),
            "correct": LETTERS[opts.index(correct)], "explanation": explanation,
            "evidence_ids": [eid], "origin": origin, "verification": {},
            "review": {"decision": "pending", "comment": ""}}


def _extractive_candidates(note: dict, pool: list[str], rng: random.Random, used: set) -> list[dict]:
    excluded = {cid for c in note.get("conflicts", []) for cid in c["chunk_ids"]}
    defs, nums, seen = [], [], set(used)
    for ev in note["evidence"]:
        if ev["chunk_id"] in excluded:
            continue
        for s in split_sentences(ev["text"]):
            if not (40 <= len(s) <= 260) or s in seen or s.endswith("?"):
                continue
            seen.add(s)
            d = _definition(s)
            if d:
                term, defn = d
                others = [t for t in pool if t.lower() != term.lower() and t.lower() not in defn.lower()]
                if len(others) >= 3:
                    rng.shuffle(others)
                    defs.append(("def", s, ev["eid"], term, defn, others[:3]))
            found = re.findall(NUM_RE, s)
            if len(set(found)) == 1 and found.count(found[0]) == 1 and not re.match(r"^\d", s):
                nums.append(("num", s, ev["eid"], found[0], None, None))
    mixed = [x for pair in zip(defs, nums) for x in pair] + defs[len(nums):] + nums[len(defs):]
    return mixed


def _build_extractive(note, qid_start, n, pool, rng, used) -> list[dict]:
    out = []
    for kind, s, eid, a, defn, others in _extractive_candidates(note, pool, rng, used):
        if len(out) >= n:
            break
        qid = f"Q{qid_start + len(out)}"
        used.add(s)
        expl = f'The study material states: "{s}"'
        if kind == "def":
            out.append(_mk(qid, note["topic"], f'Which term is described by the following statement? "{defn}."',
                           a, others, expl, eid, "extractive", rng))
        else:
            ds = _numeric_distractors(a, rng)
            if len(ds) == 3:
                blank = re.sub(rf"(?<![\d.]){re.escape(a)}(?!\d)", "____", s, count=1)
                out.append(_mk(qid, note["topic"], f"Complete the statement: {blank}", a, ds, expl, eid, "extractive", rng))
    return out


def _build_llm(note, qid_start, n) -> list[dict]:
    ev_text = "\n".join(f"[{e['eid']}] {e['text']}" for e in note["evidence"])
    data = llm.complete_json(
        "You write exam questions strictly from the provided evidence. JSON only.",
        f"Topic: {note['topic']}\nEVIDENCE:\n{ev_text}\n\nWrite {n} multiple-choice questions answerable ONLY from the "
        'evidence. Return JSON: {"questions": [{"question": str, "options": [4 strings], "correct_index": 0-3, '
        '"explanation": str, "evidence_id": "E1"}]}', temperature=0.3)
    out = []
    if isinstance(data, dict):
        for item in data.get("questions", []):
            try:
                opts = [str(o) for o in item["options"]][:4]
                idx = int(item["correct_index"])
                q = {"id": f"Q{qid_start + len(out)}", "topic": note["topic"], "question": str(item["question"]),
                     "options": dict(zip(LETTERS, opts)), "correct": LETTERS[idx],
                     "explanation": str(item.get("explanation", "")),
                     "evidence_ids": [str(item.get("evidence_id", ""))], "origin": "llm",
                     "verification": {}, "review": {"decision": "pending", "comment": ""}}
                if len(opts) == 4:
                    out.append(q)
            except (KeyError, ValueError, TypeError, IndexError):
                continue
    return out[:n]


# ------------------------------------------------------------------ failure-handling demo
def _simulated_unsupported(note: dict | None, qid_start: int) -> list[dict]:
    """Deliberately unsupported questions used to demonstrate Scenario 1.
    They pass through the SAME verification as real questions."""
    eid = note["evidence"][0]["eid"] if note and note["evidence"] else "E1"
    topic = note["topic"] if note else "General"
    base = {"topic": topic, "evidence_ids": [eid], "origin": "simulated_unsupported",
            "verification": {}, "review": {"decision": "pending", "comment": ""}}
    return [
        {**base, "id": f"Q{qid_start}", "question": "What is the capital city of France?",
         "options": {"A": "Paris", "B": "London", "C": "Rome", "D": "Berlin"}, "correct": "A",
         "explanation": "Paris is the capital of France."},
        {**base, "id": f"Q{qid_start + 1}",
         "question": "Which algorithm did Alan Turing invent in 1950 specifically for image classification?",
         "options": {"A": "Convolutional neural network", "B": "Decision tree", "C": "Linear regression", "D": "K-means"},
         "correct": "A", "explanation": "Turing invented the convolutional neural network in 1950."},
    ]


# ------------------------------------------------------------------ NODE 1: generate questions
def assessment_agent(state: AgentState) -> dict:
    notes = state.get("notes") or []
    usable = [n for n in notes if n["status"] in ("ok", "conflict") and n["study_notes"]]
    total = max(1, int(state.get("num_questions") or 5))
    pool, quiz, used = _term_pool(), [], set()
    if usable:
        base, extra = divmod(total, len(usable))
        for i, note in enumerate(usable):
            want = base + (1 if i < extra else 0)
            if want == 0:
                continue
            rng = random.Random(sum(map(ord, note["topic"])))
            qs = _build_llm(note, len(quiz) + 1, want)
            if len(qs) < want:
                qs += _build_extractive(note, len(quiz) + 1 + len(qs), want - len(qs), pool, rng, used)
            for j, q in enumerate(qs):
                q["id"] = f"Q{len(quiz) + j + 1}"
            quiz.extend(qs)
    if state.get("inject_unsupported_demo"):
        quiz.extend(_simulated_unsupported(usable[0] if usable else None, len(quiz) + 1))
    msg = {"from": "Assessment Agent", "to": "Verification",
           "content": f"Generated {len(quiz)} candidate MCQs from the Tutor Agent's evidence "
                      f"({sum(q['origin'] == 'llm' for q in quiz)} by LLM, "
                      f"{sum(q['origin'] == 'extractive' for q in quiz)} extractive, "
                      f"{sum(q['origin'].startswith('simulated') for q in quiz)} simulated-unsupported demo). "
                      "Every question now goes through evidence verification.",
           "payload": ["quiz"]}
    return {"quiz": quiz, "messages": [msg]}


# ------------------------------------------------------------------ NODE 2: verify against evidence
def verify_question(q: dict, evidence: list[dict]) -> dict:
    reasons, ev_by_id = [], {e["eid"]: e for e in evidence}
    opts = q.get("options", {})
    if len(opts) != 4 or len({str(v).strip().lower() for v in opts.values()}) != 4:
        reasons.append("The question must have four distinct options.")
    if q.get("correct") not in opts:
        reasons.append("No valid correct answer is marked.")
    ids = [i for i in q.get("evidence_ids", []) if i]
    if not ids:
        reasons.append("No source evidence is cited.")
    missing = [i for i in ids if i not in ev_by_id]
    if missing:
        reasons.append(f"Cited evidence {missing} was not among the retrieved passages (possible invented citation).")
    cited = [ev_by_id[i] for i in ids if i in ev_by_id]
    support = ans_support = best_sentence = 0.0
    if cited and q.get("correct") in opts:
        cited_text = " ".join(f"{e['section']} {e['text']}" for e in cited)
        correct = str(opts[q["correct"]])
        statement = FRAME_RE.sub(" ", q["question"]) + " " + correct
        support, ans_support = coverage(statement, cited_text), coverage(correct, cited_text)
        best_sentence = max((coverage(statement, s) for e in cited for s in split_sentences(e["text"])), default=0.0)
        if support < settings.support_threshold or best_sentence < 0.5:
            reasons.append(f"Question and answer are NOT supported by the cited evidence "
                           f"(support {support:.0%}, best sentence {best_sentence:.0%}).")
        if ans_support < 0.8:
            reasons.append(f"The marked correct answer '{correct}' does not appear in the cited evidence.")
    checked_by = "rules"
    if not reasons and q.get("origin") == "llm" and llm.llm_available():
        verdict = llm.complete_json(
            "You are a strict fact checker. Answer with JSON only.",
            "EVIDENCE:\n" + "\n".join(e["text"] for e in cited) + f"\n\nQuestion: {q['question']}\nOptions: {opts}\n"
            f"Proposed correct option: {q['correct']}\nIs the proposed answer fully supported by the evidence "
            'and are the other options wrong? JSON: {"supported": true|false, "reason": "..."}')
        checked_by = "rules+llm"
        if isinstance(verdict, dict) and verdict.get("supported") is False:
            reasons.append(f"LLM fact-check rejected it: {verdict.get('reason', 'not supported')}")
    return {"status": "flagged" if reasons else "verified", "reasons": reasons, "support": round(support, 2),
            "answer_support": round(ans_support, 2), "checked_by": checked_by}


def verification_node(state: AgentState) -> dict:
    notes = {n["topic"]: n for n in state.get("notes", [])}
    quiz, flags = state.get("quiz", []), []
    for q in quiz:
        note = notes.get(q["topic"])
        q["verification"] = verify_question(q, note["evidence"] if note else [])
        q["citations"] = citations_for(note["evidence"], q.get("evidence_ids", [])) if note else []
        if q["verification"]["status"] == "flagged":
            flags.append({"type": "unsupported_question", "topic": q["topic"], "item_id": q["id"],
                          "detail": " ".join(q["verification"]["reasons"]), "sources": q["citations"]})
    for n in notes.values():
        if n["status"] == "insufficient_evidence":
            flags.append({"type": "missing_evidence", "topic": n["topic"], "item_id": n["topic"],
                          "detail": n["message"], "sources": []})
        for c in n.get("conflicts", []):
            flags.append({"type": "conflict", "topic": n["topic"], "item_id": n["topic"],
                          "detail": f'"{c["claim_a"]}" ({c["source_a"]}) vs "{c["claim_b"]}" ({c["source_b"]}). '
                                    + c["message"], "sources": [c["source_a"], c["source_b"]]})
    ok = sum(q["verification"]["status"] == "verified" for q in quiz)
    msg = {"from": "Verification", "to": "Human Review",
           "content": f"Checked {len(quiz)} questions against evidence: {ok} verified, {len(quiz) - ok} rejected & flagged. "
                      f"{len(flags)} item(s) need a teacher decision.",
           "payload": ["quiz", "flags"]}
    return {"quiz": quiz, "flags": flags, "messages": [msg]}
