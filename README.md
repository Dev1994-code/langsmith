# ELI5 — LangSmith tracing practice

A rebuild of the LangChain Academy **ELI5** project, running entirely on free
keys. Week 4 practice: observability.

Reference repo: <https://github.com/xuro-langchain/eli5> (cloned at `../../eli5`)

---

## What this is about

The app is deliberately tiny:

```
question  ->  search the web  ->  ask an LLM to explain it simply  ->  answer
```

Two steps, about fifty lines. **The app is not the subject — LangSmith is.**

This is an observability project: how to see inside an LLM app while it runs.
Which step was slow. What the prompt actually contained *after* formatting. Why
one question produced a good answer and the next produced rubbish.

If you have ever debugged an LLM app with `print()`, this is the same instinct
with history, structure and search.

---

## Running it

```bash
cd projects/eli5_langsmith
cp .env.example .env        # paste three keys
jupyter lab eli5_01_tracing.ipynb      # kernel: Python (LangChain)
```

Or from the command line:

```bash
python eli5.py "why is the sky blue?"          # plain-Python version
python graph.py "what is complexity economics?" # LangGraph version
```

### Keys — two needed, both free, neither needs a card

| Key | Where | Required? |
| --- | --- | --- |
| `LANGSMITH_API_KEY` | <https://smith.langchain.com> → Settings → API Keys | **yes** — 5,000 traces/month |
| `GROQ_API_KEY` | <https://console.groq.com/keys> | **yes** — generous per-minute |
| `TAVILY_API_KEY` | <https://app.tavily.com> | **no** — unreachable, see below |

**No `OPENAI_API_KEY`**, and **no Tavily key**. Both are explained below.

---

## Tavily is blocked from Ethiopia

The course uses Tavily for web search. It cannot be reached from here:

```
https://app.tavily.com   HTTP 403
https://www.tavily.com   HTTP 403
https://tavily.com       HTTP 403
https://api.tavily.com   HTTP 403
```

That is a CloudFront `Request blocked` page — what AWS WAF serves for a geo or
IP restriction. Confirmed from two separate networks, with a browser
user-agent, and with DNS resolving normally to CloudFront. Groq, LangSmith,
PyPI and DuckDuckGo all return 200 from the same machine, so it is not a
connectivity problem and there is nothing to fix locally.

So `search.py` is a **fallback chain**:

| Order | Backend | Key | Notes |
| --- | --- | --- | --- |
| 1 | Tavily | needed | skipped unless `TAVILY_API_KEY` is set — works behind a VPN |
| 2 | DuckDuckGo | none | real web search, what actually runs |
| 3 | Wikipedia | none | good for general topics, useless for obscure ones |

Two things were **measured**, not assumed:

- **DuckDuckGo fails intermittently, not by rate limit.** Five queries
  back-to-back: 5/5 succeeded. The same five with a 3-second gap: 3/5. Spacing
  the calls out does not help — retrying does. The obvious "add a delay" fix
  would have made it worse.
- **Rotating its backend matters.** Across a 7-query run, one query only
  succeeded on `html` and another only on `lite`. Retrying a single backend
  three times would still have lost both, so `_duckduckgo()` rotates
  `auto → html → lite`.

`search_web()` returns `(text, backend)`, and the backend is recorded in the
trace. That is a small but genuine illustration of the course's point: when an
answer looks wrong, the trace already tells you where its context came from.

---

## How it runs without OpenAI

The course uses OpenAI throughout, including
`langsmith.wrappers.wrap_openai`, which instruments an `openai.OpenAI` client
object. That looked like a hard dependency.

It is not. Groq serves an **OpenAI-compatible** API, so the official SDK works
against it by changing one argument:

```python
wrap_openai(OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_KEY))
```

Verified working, with traces and token counts intact. The LangGraph half uses
`ChatGroq` instead of `ChatOpenAI`.

---

## Changes from the reference repo

| Reference | Here | Why |
| --- | --- | --- |
| `OpenAI()` / `gpt-3.5-turbo` | Groq via `base_url` | no OpenAI key |
| `ChatOpenAI(model_name="gpt-4o")` | `ChatGroq` | same |
| `from langchain.schema import Document` | `from langchain_core.documents import Document` | **module removed in langchain 1.x — the clone fails on import** |
| `TavilySearchResults` only | DuckDuckGo → Wikipedia chain | **Tavily returns 403 from Ethiopia** |
| `draw_mermaid_png()` | `draw_ascii()` | mermaid posts to mermaid.ink; ascii is local |

That third row is not a preference. The cloned repo's `graphs.py` will not
import on a current environment — `langchain.schema` no longer exists. Worth
knowing before you assume your setup is broken.

Where Tavily *is* reachable, note the two packages return different shapes:

```python
TavilySearchResults  ->  [{"content": ...}, ...]            a list
TavilySearch         ->  {"results": [{"content": ...}]}    a dict
```

`_tavily()` handles both. More generally, nothing downstream touches any
tool's raw output — `search_web()` always returns `(text, backend)`. A
one-line upstream change is exactly what breaks a tutorial six months after
recording.

---

## Files

```
config.py       keys, the Groq-as-OpenAI client, tracing env vars
search.py       the fallback chain: Tavily -> DuckDuckGo -> Wikipedia
                  search_chunks()  -> list of results, for retriever runs
                  search_web()     -> joined string, for plain prompts
                  as_documents()   -> the shape a retriever run needs
eli5.py         the app in plain Python — @traceable on three functions
graph.py        the same app in LangGraph — state, nodes, edges
graphs.py       three graph variants: working, buggy, flaky
langgraph.json  registers them so `langgraph dev` serves all three
eli5_01_tracing.ipynb          video 1 — @traceable and the trace tree
eli5_02_run_types.ipynb        video 2 — llm / retriever / tool run types
eli5_03_debugging_studio.ipynb video 3 — finding planted bugs from state
```

---

## Notebook 3 — debugging with Studio

```bash
langgraph dev        # serves all three graphs on http://127.0.0.1:2024
```

Studio's UI is hosted by LangSmith but talks to **your laptop** — the browser
is just a front end pointed at `localhost:2024`. Code and keys never leave the
machine. If your browser blocks localhost, `langgraph dev --tunnel` routes
through Cloudflare.

Three variants are registered, two broken on purpose:

| Graph | Bug | Visible in the answer? |
| --- | --- | --- |
| `ELI5 (working)` | none | — |
| `ELI5 (buggy)` | prompt asks for maximal technical detail | **yes** — obviously too technical |
| `ELI5 (flaky)` | search returns nothing if the question says "economics" | **no** — reads as a polite refusal |

**Neither raises an exception.** Both produce confident, grammatical prose.
That is realistic: LLM bugs are rarely crashes, they are plausible wrong
answers, and you cannot grep for those.

### The diagnosis, in one table

Reading the *answers* finds the buggy graph and misses the flaky one — a
refusal is indistinguishable from correct behaviour on a question the app
genuinely should not answer. Reading the **state** settles it immediately:

```
graph                  backend      chars   content
ELI5 (flaky)           flaky        17      'No results found.'
ELI5 (buggy)           duckduckgo   4535    'Complexity economics - Wikipedia...'
ELI5 (working)         duckduckgo   4535    'Complexity economics - Wikipedia...'
```

17 characters against 4,535. The model behaved perfectly — it was handed
nothing and said so.

The `backend` field is what makes it conclusive, and it exists only because
notebook 2 put it in the retriever's document metadata. That is the payoff for
bothering with run types.

### A mistake worth keeping

The probe table originally judged failure by length — "fewer than 50
characters". It reported a genuine search failure as `ok` at 92 characters,
because the real web search had hiccuped for an unrelated reason.

A length threshold cannot distinguish *deliberately sabotaged* from *the
internet hiccuped*. The backend label can, so the table now judges by that and
reports the two cases differently.

### The two bugs need opposite techniques

| | flaky | buggy |
| --- | --- | --- |
| found by | inspecting **state** | comparing **prompts** |
| visible in a trace? | yes — empty documents | no, nothing malfunctioned |
| visible in the output? | no | yes |

Tracing finds the bug you cannot see in the output; reading the output finds
the bug the trace cannot show you. Neither replaces the other.

---

## Notebook 2 — run types

`run_type` tells LangSmith *what kind* of work a function did, which unlocks
per-type rendering: messages by role for `llm`, document cards for
`retriever`, tool steps for `tool`.

**The real lesson is that the type alone is not enough — each type has a shape
contract, and breaking it fails silently.** Annotate a function
`run_type="retriever"` but return plain strings and the run still traces; you
just lose the document cards and never find out. The notebook does this
deliberately (`retrieve_docs_wrong`) so you can compare the two in the UI.

Unlike the reference course, which uses three hardcoded strings, the retriever
demo here retrieves **real** documents and puts the answering backend in each
document's metadata — so the trace records which search engine produced the
context.

### Three Groq differences, all found by testing

The course's tool-calling example does not port directly:

1. **`tool_choice="required"` fails** — `400 Tool choice is required, but model
   did [not call one]`. You cannot force a call, so the demo question has to be
   something the model genuinely cannot know. "What is LangSmith used for?"
   gets answered from memory; weather does not.
2. **The follow-up call must keep `tools=`.** The course does
   `call_openai(inputs, None)` for the final answer. On `gpt-oss-120b` that
   fails with `400 Tool choice is none, but model called a tool` — it attempts
   a built-in tool even when none are offered.
3. **The tool must return a definitive answer.** Wired to the real web search,
   the model looped four times with reworded queries because snippets never
   contained actual weather. It was behaving correctly — the tool was not
   answering. A stub returning concrete data terminates in one call.

Point 3 is a genuine lesson about agents rather than a workaround: **a tool
that returns vague results causes retry loops**, and the trace is where you
see it happen.

---

## The two sources of tracing

This is the thing the notebook is built to show.

| | plain Python (`eli5.py`) | LangGraph (`graph.py`) |
| --- | --- | --- |
| tracing code you write | `@traceable` per function | **none** |
| what you can see | only what you decorated | every component, typed |
| flow control | ordinary Python | an explicit graph |

The LangGraph version has **no tracing code at all** and produces a *richer*
trace, because LangChain components report themselves through a callback system
LangSmith hooks into.

The catch: that only covers LangChain components. Your own functions still need
`@traceable`. Knowing which of the two you are relying on is what tells you why
something is missing from a trace.

### How tracing is switched on

There is no `langsmith.start()`. It is entirely environment variables:

| Variable | Effect |
| --- | --- |
| `LANGSMITH_TRACING=true` | master switch — unset and nothing is sent |
| `LANGSMITH_API_KEY` | which account receives the traces |
| `LANGSMITH_PROJECT` | which project they are filed under |
| `LANGSMITH_ENDPOINT` | the server (only changes for self-hosting) |

Set `LANGSMITH_TRACING=false` to run without tracing — useful when looping over
a thousand inputs.

---

## What to look for in the UI

Open <https://smith.langchain.com>, project **eli5-bot**, newest run.

- **The tree** — `eli5` with `search` and `explain` nested under it. That
  structure came from the decorators, not from configuration.
- **The LLM run inside `explain`** — the prompt *after* formatting, with search
  results interpolated. The most useful thing in the UI, because most prompt
  bugs are formatting bugs and those are invisible in your source.
- **Latency per step** — search or model? Guessing is usually wrong.
- **Token counts** — captured by `wrap_openai`, so cost is attributable per run.
- **History** — re-running a cell does not erase the previous trace.

---

## The rest of the course

| # | Notebook | Teaches |
| --- | --- | --- |
| 1 | tracing | `@traceable`, the trace tree — **this one** |
| 2 | types | marking runs as `llm` / `retriever` / `tool` so the UI renders them |
| 3 | debugging | finding a planted bug from traces alone |
| 4 | prompting | Prompt Hub — editing prompts without touching code |
| 5 | experiment | datasets and evaluators — LangSmith's answer to Ragas |

Notebook 3 is the interesting one. The reference repo ships deliberately broken
variants in `graphs.py`:

- `eli5_buggy` — prompted to answer with "maximal technical detail", the exact
  opposite of ELI5
- `eli5_flaky` — `search` silently returns `"No results found."` whenever the
  question contains the word `"economics"`

Both produce plausible-looking output. Finding them from traces is the skill.

Notebook 5 will feel familiar after the VAT project: a dataset of
question/answer pairs plus LLM-judged evaluators. Same idea as Ragas, different
product — `dataset.csv` in the reference repo holds 62 lines of ELI5 answers to
grade against.

---

## Verification status

Honest account, so you know what to expect on first run:

| Thing | Status |
| --- | --- |
| Groq via the OpenAI SDK + `wrap_openai` | **verified** — real completion, token counts returned |
| `search_web()` fallback chain | **verified** — 6/6 questions answered, zero keys |
| Wikipedia backend | **verified** |
| `draw_ascii()` graph rendering | **verified** |
| All four modules + 10 notebook cells | **compile clean** |
| Tavily | **verified blocked** — 403 from every hostname |
| The LangSmith trace upload | **verified** — traces land in the `eli5-bot` project |

Both the plain-Python app and the LangGraph app appear as separate root runs
(`eli5` and `LangGraph`), which is how you tell the two halves apart in the UI.

If runs ever stop appearing, check in this order:

1. `LANGSMITH_TRACING` is `true` (print `config.tracing_status()`)
2. the key is really in `.env` and `override=True` picked it up
3. you are looking at the **eli5-bot** project, not Default
