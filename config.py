"""Settings and the one piece of real setup in this project.

The course uses OpenAI. We do not have an OpenAI key, and we do not need one:
Groq serves an **OpenAI-compatible** API, so the official `openai` SDK talks to
it unchanged if you point `base_url` at Groq and pass a Groq key.

That matters here specifically because the whole course is built on
`langsmith.wrappers.wrap_openai`, which instruments an `OpenAI` client object.
Swap the client's base_url and the wrapper keeps working — verified, traces and
token counts included.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent

# override=True so editing .env and re-running a cell actually takes effect.
# Without it, a value already in the shell environment silently wins and you
# spend twenty minutes wondering why your new key is being ignored.
load_dotenv(ROOT / ".env", override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_MODEL = "openai/gpt-oss-120b"

# LangSmith reads these from the environment, not from code. Setting them here
# means importing this module is enough to turn tracing on.
os.environ.setdefault("LANGSMITH_TRACING", "true")
os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
os.environ.setdefault("LANGSMITH_PROJECT", "eli5-bot")

KEY_SOURCES = {
    "GROQ_API_KEY": "https://console.groq.com/keys",
    "TAVILY_API_KEY": "https://app.tavily.com",
    "LANGSMITH_API_KEY": "https://smith.langchain.com  (Settings -> API Keys)",
}

# Tavily is deliberately NOT here. It is unreachable from Ethiopia — every
# hostname returns a CloudFront 403 "Request blocked", which is what AWS WAF
# serves for a geo restriction. search.py falls back to DuckDuckGo and
# Wikipedia, neither of which needs a key, so requiring a Tavily key would
# block setup over a backend the project does not use.
REQUIRED_KEYS = ("GROQ_API_KEY", "LANGSMITH_API_KEY")


def require_keys(*names: str) -> None:
    """Fail early, naming the key and where to get it."""
    wanted = names or REQUIRED_KEYS
    missing = [n for n in wanted if not os.getenv(n)]
    if missing:
        lines = "\n".join(f"  {n:18s} {KEY_SOURCES[n]}" for n in missing)
        raise RuntimeError(
            f"Missing {', '.join(missing)} in {ROOT / '.env'}\n{lines}"
        )


def openai_client():
    """An `openai.OpenAI` client pointed at Groq, wrapped for LangSmith.

    `wrap_openai` is what makes every completion show up in the trace tree as
    an LLM run — with the prompt, the response and token counts — rather than
    an opaque function call.
    """
    from langsmith.wrappers import wrap_openai
    from openai import OpenAI

    require_keys("GROQ_API_KEY")
    return wrap_openai(OpenAI(base_url=GROQ_BASE_URL, api_key=GROQ_API_KEY))


def chat_model(temperature: float = 0):
    """LangChain chat model, for the LangGraph half of the project.

    LangChain models are traced automatically — no wrapper needed, because the
    callback system already reports every invocation to LangSmith.
    """
    from langchain_groq import ChatGroq

    require_keys("GROQ_API_KEY")
    return ChatGroq(model=CHAT_MODEL, api_key=GROQ_API_KEY,
                    temperature=temperature)


def tracing_status() -> dict:
    return {
        "LANGSMITH_TRACING": os.getenv("LANGSMITH_TRACING"),
        "LANGSMITH_PROJECT": os.getenv("LANGSMITH_PROJECT"),
        "LANGSMITH_ENDPOINT": os.getenv("LANGSMITH_ENDPOINT"),
        "langsmith key set": bool(LANGSMITH_API_KEY),
        "groq key set": bool(GROQ_API_KEY),
        "tavily key set": bool(TAVILY_API_KEY),
        "chat model": CHAT_MODEL,
    }
