"""The ELI5 app, written in plain Python — no LangChain, no LangGraph.

This version exists to make one point: **tracing is not a LangChain feature.**
Three ordinary functions, one decorator each, and the whole call tree shows up
in LangSmith.

    eli5(question)
      ├── search(question)       -> web results
      └── explain(question, ctx) -> the answer
            └── the LLM call itself, from wrap_openai

`@traceable` is what creates each box in that tree. Remove it and the function
still runs — you just cannot see inside it any more.

Run directly:
    python eli5.py "why is the sky blue?"
"""

from __future__ import annotations

import os
import sys

from langsmith import traceable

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

_client = None


def client():
    global _client
    if _client is None:
        _client = config.openai_client()
    return _client


@traceable
def search(question: str) -> str:
    """Appears in LangSmith as a child run named "search".

    `search_web` returns (text, backend). Returning both from here means the
    trace records *which* backend answered — so when a run looks wrong, the
    trace already tells you where the context came from.
    """
    text, backend = search_web(question)
    print(f"  [search via {backend}]")
    return text


@traceable
def explain(question: str, context: str) -> str:
    """Appears as "explain", with the LLM call nested inside it."""
    formatted = PROMPT.format(question=question, context=context)
    completion = client().chat.completions.create(
        messages=[
            {"role": "system", "content": formatted},
            {"role": "user", "content": question},
        ],
        model=config.CHAT_MODEL,
    )
    return completion.choices[0].message.content


@traceable
def eli5(question: str) -> str:
    """The parent run. Everything else nests under this one."""
    context = search(question)
    return explain(question, context)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is LangChain?"
    config.require_keys()
    print(f"Q: {q}\n")
    print(eli5(q))
    print(f"\n-- traced to LangSmith project: {os.getenv('LANGSMITH_PROJECT')}")
