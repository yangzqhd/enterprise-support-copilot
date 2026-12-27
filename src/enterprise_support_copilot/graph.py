"""The routed pipeline as a LangGraph graph (Stage 4; evaluated in notebooks/experiments.ipynb).

    classify --out_of_domain--> refuse
             --account_lookup--> lookup_account -> retrieve -> generate
             --simple---------> retrieve -> generate --refused?--> hyde_retry

Prompts are loaded from prompts/*.json by version, so every run uses exactly the evaluated prompts.
"""
import json
import re
from functools import lru_cache
from typing import Callable, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from . import config

ROUTES = ("simple", "account_lookup", "out_of_domain")
REFUSAL = ("Sorry, I can only help with questions about your own Wix sites and account. "
           "I can't help with that request.")
PROMPT_VERSIONS = {"answer": "v1", "account": "account_v1", "router": "v1", "hyde": "hyde_v1"}


def refuses(answer: str) -> bool:
    return bool(re.search(r"i don'?t know", answer, re.I))


def parse_route(text: str):
    """(route, reason), or (None, raw text) when the reply isn't JSON with a known route."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return (d["route"], d.get("reason", "")) if d.get("route") in ROUTES else (None, text[:120])


def load_prompts():
    p = config.PROMPTS_DIR
    gen = json.load(open(p / "gen_prompts.json"))
    return {"answer": gen[PROMPT_VERSIONS["answer"]], "account": gen[PROMPT_VERSIONS["account"]],
            "router": json.load(open(p / "router_prompts.json"))[PROMPT_VERSIONS["router"]],
            "hyde": json.load(open(p / "rewrite_prompts.json"))[PROMPT_VERSIONS["hyde"]]}


def get_llm(model: str = None):
    import os
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model or config.GENERATOR_MODEL, base_url=config.GEMINI_BASE_URL,
                      api_key=os.environ["GEMINI_API_KEY"], temperature=0, max_tokens=512, max_retries=3, timeout=30)


class State(TypedDict, total=False):
    question: str
    route: str
    route_reason: str
    router_parse_failed: bool
    account_data: str
    context: str
    retrieved_ids: list
    answer: str
    retried: bool
    llm_calls: int
    input_tokens: int
    output_tokens: int


def build_graph(llm, retrieve: Callable[[str], tuple], account_tool: Callable[[str], str], prompts: dict = None):
    """retrieve(query) -> (context, retrieved_ids); account_tool(question) -> str. Injected so tests can stub them."""
    prompts = prompts or load_prompts()
    chain = lambda system: ChatPromptTemplate.from_messages([("system", system), ("human", "{question}")]) | llm
    router_chain, answer_chain = chain(prompts["router"]), chain(prompts["answer"])
    account_chain, hyde_chain = chain(prompts["account"]), chain(prompts["hyde"])

    def call(s, c, inputs):
        """Invoke a chain, returning (text, state update with the call and token counters advanced)."""
        msg = c.invoke(inputs)
        usage = getattr(msg, "usage_metadata", None) or {}
        return msg.content.strip(), {"llm_calls": s["llm_calls"] + 1,
                                     "input_tokens": s["input_tokens"] + usage.get("input_tokens", 0),
                                     "output_tokens": s["output_tokens"] + usage.get("output_tokens", 0)}

    def classify(s):
        text, upd = call(s, router_chain, {"question": s["question"]})
        route, why = parse_route(text)
        # Unparseable router replies fall back to normal RAG, which has its own refusal.
        return {**upd, "route": route or "simple", "route_reason": why, "router_parse_failed": route is None}

    def refuse(s):
        return {"answer": REFUSAL, "context": "", "retrieved_ids": []}

    def lookup_account(s):
        return {"account_data": account_tool(s["question"])}

    def do_retrieve(s):
        context, ids = retrieve(s["question"])
        return {"context": context, "retrieved_ids": ids}

    def generate(s):
        if s["route"] == "account_lookup":
            text, upd = call(s, account_chain, {"account": s["account_data"], "context": s["context"],
                                                "question": s["question"]})
        else:
            text, upd = call(s, answer_chain, {"context": s["context"], "question": s["question"]})
        return {**upd, "answer": text}

    def hyde_retry(s):
        """Search with a hypothetical answer (used only as a query, never as context) and regenerate.
        The original answer is kept if the retry still refuses."""
        excerpt, upd = call(s, hyde_chain, {"question": s["question"]})
        context, ids = retrieve(excerpt)
        answer, upd = call({**s, **upd}, answer_chain, {"context": context, "question": s["question"]})
        upd["retried"] = True
        if not refuses(answer):
            upd.update(answer=answer, context=context, retrieved_ids=ids)
        return upd

    def after_generate(s):
        return "hyde_retry" if s["route"] == "simple" and not s.get("retried") and refuses(s["answer"]) else END

    g = StateGraph(State)
    for name, fn in [("classify", classify), ("refuse", refuse), ("lookup_account", lookup_account),
                     ("retrieve", do_retrieve), ("generate", generate), ("hyde_retry", hyde_retry)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", lambda s: s["route"],
                            {"out_of_domain": "refuse", "account_lookup": "lookup_account", "simple": "retrieve"})
    g.add_edge("refuse", END)
    g.add_edge("lookup_account", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_conditional_edges("generate", after_generate, {"hyde_retry": "hyde_retry", END: END})
    g.add_edge("hyde_retry", END)
    return g.compile()


def run(app, question: str) -> dict:
    """Run one question through the graph. Returns the final state (answer, route, ids, counters, ...)."""
    s = app.invoke({"question": question, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "retried": False})
    if s["route"] == "account_lookup":                 # what the answer was grounded in, for faithfulness scoring
        s["grounding"] = f"Account data:\n{s['account_data']}\n\nHelp articles:\n{s['context']}"
    else:
        s["grounding"] = s.get("context", "")
    return s


@lru_cache(maxsize=1)
def get_default_app():
    """The default graph: Gemini generator, Chroma retrieval, mock account tool."""
    from .account import mock_account_tool
    from .retrieval import retrieve
    return build_graph(get_llm(), retrieve, mock_account_tool)
