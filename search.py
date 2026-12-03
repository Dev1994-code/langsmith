"""Web search, with a fallback chain.

## Why this is not just Tavily

The course uses Tavily. **Tavily is unreachable from Ethiopia** — every
hostname (`app`, `www`, apex and `api`) returns a CloudFront 403 "Request
blocked", which is what AWS WAF serves for a geo or IP restriction. Verified
from two different networks, with a browser user-agent, and with DNS resolving
normally. Nothing to fix locally.

So search here is pluggable, and tries in this order:

    1. Tavily      only if TAVILY_API_KEY is set (works behind a VPN)
    2. DuckDuckGo  no key, real web search
    3. Wikipedia   no key, last resort

The fallback is not defensive padding — DuckDuckGo returned "No results found"
on the very first call during testing and worked on every call after, so a
single backend would have produced a confusing intermittent failure.

## A note for the course

`search_web()` returns `(text, backend_used)` so the notebook can report which
backend answered. That shows up in the LangSmith trace, which is a small but
real demonstration of why tracing beats print statements: when a run returns
something odd, the trace already records *where it came from*.
"""

from __future__ import annotations

import warnings

import config

warnings.filterwarnings("ignore", message=".*langchain-community.*")

NO_RESULTS = "No results found."


# ----------------------------------------------------------------- Tavily

def _tavily(question: str, max_results: int) -> list[str]:
    from langchain_tavily import TavilySearch

    tool = TavilySearch(max_results=max_results,
                        tavily_api_key=config.TAVILY_API_KEY)
    payload = tool.invoke({"query": question})

    # The old community tool returned a list; the current one returns a dict.
    # Handling both means this keeps working whichever package is installed.
    results = payload.get("results", []) if isinstance(payload, dict) else payload
    out = []
    for item in results or []:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            text = item.get("content") or item.get("raw_content") or ""
            if text:
                out.append(text)
    return out


# ------------------------------------------------------------- DuckDuckGo

DDG_BACKENDS = ("auto", "html", "lite")


def _duckduckgo(question: str, max_results: int) -> list[str]:
    """Query DuckDuckGo, rotating backends until one answers.

    ddgs fails **intermittently**, not by rate limit — measured: 5/5 queries
    succeeded with no gap between them, while the same 5 with a 3-second gap
    got 3/5. Spacing the calls out does not help; retrying does.

    Rotation is not redundant retrying either. In a 7-query run, one query
    only succeeded on `html` and another only on `lite`, so trying a single
    backend three times would still have lost both.
    """
    from ddgs import DDGS

    for backend in DDG_BACKENDS:
        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(question, max_results=max_results,
                                      backend=backend))
        except Exception:
            continue
        texts = [f"{h.get('title', '')}\n{h.get('body', '')}".strip()
                 for h in hits if h.get("body")]
        if texts:
            return texts
    return []


# --------------------------------------------------------------- Wikipedia

def _wikipedia(question: str, max_results: int) -> list[str]:
    import wikipedia

    # search() first, then summary(auto_suggest=False).
    #
    # Calling summary("LangChain") directly fails: auto-suggest rewrites it to
    # "lang chain" and raises PageError. Searching first gives the real title,
    # and auto_suggest=False stops it being helpfully mangled again.
    titles = wikipedia.search(question, results=max_results)
    out = []
    for title in titles[:max_results]:
        try:
            out.append(wikipedia.summary(title, sentences=4, auto_suggest=False))
        except Exception:
            continue  # disambiguation pages and redirects — just skip
    return out


# ------------------------------------------------------------------ public

BACKENDS = [("tavily", _tavily), ("duckduckgo", _duckduckgo),
            ("wikipedia", _wikipedia)]


def search_chunks(question: str, max_results: int = 2,
                  prefer: str | None = None) -> tuple[list[str], str]:
    """Search the web. Returns (list_of_result_texts, backend_used).

    The list form matters for `run_type="retriever"` traces: LangSmith renders
    each retrieved document separately, so joining them into one string first
    would collapse three results into one unreadable block.

    Args:
        question: the search query.
        max_results: how many results to ask the backend for.
        prefer: force a single backend — "duckduckgo", "wikipedia" or
            "tavily". Useful for comparing them side by side.
    """
    chain = BACKENDS
    if prefer:
        chain = [(n, f) for n, f in BACKENDS if n == prefer] or BACKENDS

    errors = []
    for name, fn in chain:
        if name == "tavily" and not config.TAVILY_API_KEY:
            errors.append("tavily: no TAVILY_API_KEY")
            continue
        try:
            chunks = fn(question, max_results)
            if chunks:
                return chunks, name
            errors.append(f"{name}: empty")
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}")

    return [f"{NO_RESULTS} ({'; '.join(errors)})"], "none"


def search_web(question: str, max_results: int = 2,
               prefer: str | None = None) -> tuple[str, str]:
    """Search the web. Returns (text, backend_used) — results joined."""
    chunks, backend = search_chunks(question, max_results, prefer)
    return "\n\n".join(chunks), backend


def as_documents(chunks: list[str], backend: str) -> list[dict]:
    """Shape results the way a LangSmith retriever run expects.

    `run_type="retriever"` only gets the special document rendering if each
    item is a dict with exactly these keys. Return plain strings and the run
    still traces, but the UI shows a flat list instead of document cards.
    """
    return [{"page_content": text,
             "type": "Document",
             "metadata": {"backend": backend, "rank": i}}
            for i, text in enumerate(chunks, 1)]
