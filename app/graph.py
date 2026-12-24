"""Step 4: the LangGraph flow that ties search, model and checks together.

    retrieve -> answer -> check -> finish
       |          ^         |  \\
       |          +- retry -+   +-> not_found
       +-> not_found (nothing retrieved)
"""
import logging
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app import config

log = logging.getLogger("uvicorn.error")

NOT_FOUND = "Not found in the documents."
MAX_TRIES = 2
MIN_QUOTE_CHARS = 8  # a one-word quote would "match" almost anywhere


class State(TypedDict, total=False):
    question: str
    config: str
    retrieved: list[dict]
    draft: object        # Draft, or None when the reply could not be read
    citations: list[dict]
    problem: str         # why the check failed; sent back to the model on a retry
    tries: int
    input_tokens: int
    output_tokens: int
    answer: str
    found: bool


# Characters a model may swap when it copies text: curly and straight quote marks, dashes, brackets
BULLETS = "\u25cf\u2022\u25cb"
SAME = ["\"'\u2018\u2019\u201c\u201d", "-\u2013\u2014", "<\u2039", ">\u203a"]


def find_quote(quote: str, text: str) -> str | None:
    """Find a quote in a passage and return the passage's own words, or None.

    Case, spacing, bullets and the look-alike characters above may differ. Words may not.
    """
    def one(char: str) -> str:
        group = next((group for group in SAME if char in group), None)
        if group is None:
            return re.escape(char)
        # PDFs break words after a hyphen: "36-" on one line, "hour" on the next
        return f"[{re.escape(group)}]" + (r"\s*" if char in SAME[1] else "")

    def whole(word: str) -> str:
        if word[-1] in ",;" and len(word) > 1:
            # A model often joins a bullet list with commas. Accept that only before a real bullet
            return "".join(one(c) for c in word[:-1]) + rf"(?:{word[-1]}|(?=\s*[{BULLETS}]))"
        return "".join(one(c) for c in word)

    # Between words, allow line breaks and the bullet points a model tends to leave out
    pattern = rf"[\s{BULLETS}]+".join(whole(word) for word in quote.split())
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group() if match else None


def check_citations(draft, passages: list[dict]) -> tuple[list[dict], str]:
    """Keep a quote only if its words really are in one of the passages.

    Models sometimes copy a quote correctly but give the wrong passage number, so
    the number is only a hint about where to look first. The document and page we
    return are those of the passage that holds the words.
    """
    if draft is None:
        return [], "The reply was not the JSON object described."
    good, bad = [], 0
    for c in draft.citations:
        words = None
        if len(c.quote.strip()) >= MIN_QUOTE_CHARS:
            for _, p in sorted(enumerate(passages, start=1), key=lambda item: item[0] != c.passage):
                words = find_quote(c.quote, p["text"])
                if words:
                    good.append({"doc_id": p["doc_id"], "page": p["page"], "quote": words})
                    break
        if words is None:
            bad += 1
    if bad:
        return good, (f"{bad} quote(s) were not copied word for word from the passages. "
                      "Copy each as one unbroken piece, without '...'.")
    if not good:
        return [], "The answer had no quotes."
    return good, ""


def build_graph(searcher, model):
    def retrieve(state: State) -> State:
        return {"retrieved": searcher.search(state["question"], state["config"]),
                "tries": 0, "input_tokens": 0, "output_tokens": 0, "problem": ""}

    def answer(state: State) -> State:
        draft, (tokens_in, tokens_out) = model.draft(state["question"], state["retrieved"], state["problem"])
        return {"draft": draft, "tries": state["tries"] + 1,
                "input_tokens": state["input_tokens"] + tokens_in,
                "output_tokens": state["output_tokens"] + tokens_out}

    def check(state: State) -> State:
        """Two checks: are the quotes real, and do they back up the answer?"""
        draft = state["draft"]
        if draft is not None and not draft.found:
            return {"citations": [], "problem": ""}
        citations, problem = check_citations(draft, state["retrieved"])
        if problem:
            log.info("Rejected: %s", problem)
            return {"citations": citations, "problem": problem}
        supported, (tokens_in, tokens_out) = model.verify(draft.answer, [c["quote"] for c in citations])
        if not supported:
            problem = "The quotes do not support everything in the answer."
            log.info("Rejected: %s", problem)
        return {"citations": citations, "problem": problem,
                "input_tokens": state["input_tokens"] + tokens_in,
                "output_tokens": state["output_tokens"] + tokens_out}

    def finish(state: State) -> State:
        return {"answer": state["draft"].answer, "found": True}

    def not_found(state: State) -> State:
        return {"answer": NOT_FOUND, "found": False, "citations": []}

    def after_retrieve(state: State) -> str:
        return "answer" if state["retrieved"] else "not_found"

    def after_check(state: State) -> str:
        draft = state["draft"]
        if draft is not None and not draft.found:
            return "not_found"  # the model says the passages lack the answer
        if not state["problem"]:
            return "finish"
        # One bad quote rejects the whole answer: part of it would have no support
        return "answer" if state["tries"] < MAX_TRIES else "not_found"

    graph = StateGraph(State)
    for node in (retrieve, answer, check, finish, not_found):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, ["answer", "not_found"])
    graph.add_edge("answer", "check")
    graph.add_conditional_edges("check", after_check, ["finish", "answer", "not_found"])
    graph.add_edge("finish", END)
    graph.add_edge("not_found", END)
    return graph.compile()


def cost_usd(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * config.PRICE_IN + tokens_out * config.PRICE_OUT) / 1_000_000
