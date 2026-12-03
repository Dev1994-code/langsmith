"""The same app, rebuilt in LangGraph.

Identical behaviour, different structure. Worth building both because the
comparison is the lesson: with LangGraph you did not add a single `@traceable`,
and the trace is *richer* — because LangChain components report themselves
through the callback system automatically.

A graph is three things:

    STATE   a dict definition saying what gets passed around
    NODES   functions that take state and return the keys they changed
    EDGES   the wiring that says which node runs next

    START -> search -> explain -> END
"""

from __future__ import annotations

from typing import List

# NOTE: the course writes `from langchain.schema import Document`.
# That module was REMOVED in langchain 1.x, so the original repo fails on
# import. This is the current location.
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

import config
from search import search_web

PROMPT = """You are a professor and expert in explaining complex topics in a \
way that is easy to understand.
Your job is to answer the provided question so that even a 5 year old can \
understand it.
You have provided with relevant background context to answer the question.

Question: {question}

Context: {context}

Answer:"""


class InputState(TypedDict):
    """What a caller must supply. Keeps `ask()` from having to pass empties."""
    question: str


class GraphState(TypedDict):
    """Everything the graph carries between nodes."""
    question: str
    documents: List[Document]
    messages: List[str]


def search(state: GraphState) -> dict:
    """Node 1. Returns only the keys it changed; LangGraph merges them in."""
    question = state["question"]
    documents = state.get("documents", [])
    text, backend = search_web(question)
    # The backend goes in the Document metadata, so it travels with the
    # context into the trace rather than being lost at the boundary.
    documents.append(Document(page_content=text, metadata={"backend": backend}))
    return {"documents": documents, "question": question}


def explain(state: GraphState) -> dict:
    """Node 2. The LLM call here is traced without any decorator."""
    question = state["question"]
    documents = state.get("documents", [])
    context = "\n".join(d.page_content for d in documents)
    generation = config.chat_model().invoke(
        [HumanMessage(content=PROMPT.format(question=question, context=context))]
    )
    return {"question": question, "messages": [generation]}


def build():
    graph = StateGraph(GraphState, input_schema=InputState)
    graph.add_node("search", search)
    graph.add_node("explain", explain)
    graph.add_edge(START, "search")
    graph.add_edge("search", "explain")
    graph.add_edge("explain", END)
    return graph.compile()


app = build()


def ask(question: str) -> None:
    """Stream the run and print whatever a node put in `messages`.

    `stream_mode="updates"` yields one dict per node as it finishes, which is
    why you see the shape of the graph in the output rather than one blob.
    """
    for output in app.stream({"question": question}, stream_mode="updates"):
        for _node, value in output.items():
            if isinstance(value, dict) and value.get("messages"):
                print(value["messages"][0].content)


if __name__ == "__main__":
    import sys

    config.require_keys()
    q = " ".join(sys.argv[1:]) or "What is complexity economics?"
    print(f"Q: {q}\n")
    ask(q)
