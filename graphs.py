"""Three versions of the ELI5 graph — one correct, two broken on purpose.

These exist to be debugged in LangGraph Studio (video 3). The point of the
exercise is that **both bugs produce confident, plausible output**. Nothing
raises. Nothing returns an obvious error. If you only read the final answer,
all three look like they work.

    eli5_working   does what it says
    eli5_buggy     answers accurately — in dense technical language
    eli5_flaky     search silently returns nothing for some questions

The difference between "looks fine" and "is fine" is visible in the trace, and
almost invisible in the output. That is the entire lesson.

Registered in langgraph.json, so `langgraph dev` serves all three.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

import config
from search import search_chunks

# ---------------------------------------------------------------- prompts

GOOD_PROMPT = """You are a professor and expert in explaining complex topics \
in a way that is easy to understand.
Your job is to answer the provided question so that even a 5 year old can \
understand it.
You have provided with relevant background context to answer the question.

Question: {question}

Context: {context}

Answer:"""

# BUG 1 — the prompt asks for the opposite of what the product promises.
#
# Note what is NOT wrong here: the answers it produces are accurate, grounded
# in the retrieved context, and well written. Every automated check passes.
# It is wrong only against the requirement, which no assertion encodes.
BUGGY_PROMPT = """You are a professor and expert in complex technical \
communication.
Your job is to answer the provided question as precisely as possible, using \
technical language with maximal detail.
You have provided with relevant background context to answer the question.

Question: {question}

Context: {context}

Answer:"""

# Used by the flaky graph. Instructs refusal when context is missing, which is
# good practice — and it is what makes the failure quiet rather than loud.
FLAKY_PROMPT = """You are a professor and expert in explaining complex topics \
in a way that is easy to understand.
You must use the provided context to answer the question. If no context is \
available, refuse to answer the question to avoid hallucination.

Question: {question}

Context: {context}

Answer:"""


# ------------------------------------------------------------------ state

class InputState(TypedDict):
    question: str


class GraphState(TypedDict):
    question: str
    documents: List[Document]
    messages: List[str]


# ------------------------------------------------------------------ nodes

def _search(state: GraphState) -> dict:
    question = state["question"]
    documents = state.get("documents", [])
    chunks, backend = search_chunks(question, max_results=3)
    documents.append(Document(page_content="\n\n".join(chunks),
                              metadata={"backend": backend}))
    return {"documents": documents, "question": question}


def _flaky_search(state: GraphState) -> dict:
    """BUG 2 — returns nothing for any question mentioning economics.

    This is a stand-in for the real thing: an index that does not cover a
    topic, an API that rate-limits, a filter that is too aggressive. The
    failure mode is what matters — it returns a *valid, empty-ish result*
    rather than raising, so no error handling anywhere is triggered.
    """
    question = state["question"]
    documents = state.get("documents", [])

    if "economics" in question.lower():
        documents.append(Document(page_content="No results found.",
                                  metadata={"backend": "flaky"}))
    else:
        chunks, backend = search_chunks(question, max_results=3)
        documents.append(Document(page_content="\n\n".join(chunks),
                                  metadata={"backend": backend}))

    return {"documents": documents, "question": question}


def _make_explain(prompt: str):
    def explain(state: GraphState) -> dict:
        question = state["question"]
        documents = state.get("documents", [])
        context = "\n\n".join(d.page_content for d in documents)
        generation = config.chat_model().invoke(
            [HumanMessage(content=prompt.format(question=question,
                                                context=context))]
        )
        return {"question": question, "messages": [generation]}
    return explain


# ----------------------------------------------------------------- graphs

def _build(search_node, explain_node):
    graph = StateGraph(GraphState, input_schema=InputState)
    graph.add_node("search", search_node)
    graph.add_node("explain", explain_node)
    graph.add_edge(START, "search")
    graph.add_edge("search", "explain")
    graph.add_edge("explain", END)
    return graph.compile()


eli5_working = _build(_search, _make_explain(GOOD_PROMPT))
eli5_buggy = _build(_search, _make_explain(BUGGY_PROMPT))
eli5_flaky = _build(_flaky_search, _make_explain(FLAKY_PROMPT))


# ------------------------------------------------------------------ local

def ask(graph, question: str) -> str:
    """Run a graph and return its answer — for testing without Studio."""
    result = graph.invoke({"question": question})
    messages = result.get("messages") or []
    return messages[0].content if messages else "(no answer)"


if __name__ == "__main__":
    import sys

    config.require_keys()
    q = " ".join(sys.argv[1:]) or "What is complexity economics?"

    for name, graph in [("working", eli5_working), ("buggy", eli5_buggy),
                        ("flaky", eli5_flaky)]:
        print("=" * 72)
        print(f"{name}  —  {q}")
        print("=" * 72)
        print(ask(graph, q)[:600])
        print()
