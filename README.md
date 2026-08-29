# Research Assistant Agent

Give it a topic or question. It autonomously:
1. Decides what to search for
2. Searches the web (DuckDuckGo, free, no API key)
3. Fetches and extracts the readable text of promising pages
4. Judges whether it has enough information, or searches again to fill a gap
5. Writes a final synthesized report with inline citations `[1]`, `[2]`, ...

This is a genuine agent loop, not a fixed pipeline: the model decides its own
next tool call each round based on what it has found so far, using OpenAI's
function calling. A small FastAPI web app puts a live, futuristic UI on top
of it — you watch the agent's search/fetch trace stream in real time and get
a formatted, cited report when it's done.

## How it works

- `tools.py` — the two tools the agent can call: `web_search()` (DuckDuckGo,
  via the `ddgs` package) and `fetch_page()` (downloads a URL and extracts
  the main article text with `trafilatura`, stripping nav/ads/boilerplate).
- `agent.py` — the agent loop, exposed as `run_agent_stream()`: a generator
  that sends the conversation + tool definitions to the OpenAI API, executes
  whatever tool calls come back, feeds the results in as `role: tool`
  messages, and yields progress events (`status`, `tool_call`,
  `tool_result`, `final`, `error`) as it goes, repeating until the model
  responds with plain text instead of a tool call (its final report) or a
  max-iteration cap is hit. `run_agent()` is a thin wrapper that just
  returns the final report string.
- `app.py` — a FastAPI app that serves the UI at `/` and streams
  `run_agent_stream()`'s events to the browser as Server-Sent Events at
  `POST /api/research`.
- `static/index.html` — the frontend: a single self-contained page (no
  build step, no frontend framework) with a dark, glassy, futuristic look,
  a live agent-trace panel, and a rendered report panel with copy/download.

Only the OpenAI API calls cost money — search and page-fetching are free.
With `gpt-4o-mini` (the default model), a full research run typically costs
a small fraction of a cent.

## Setup

```bash
cd research-agent
pip install -r requirements.txt
cp .env.example .env   # then edit .env and add your OPENAI_API_KEY
```

## Run

```bash
uvicorn app:app --reload
```

Then open **http://127.0.0.1:8000** in your browser, type a research
question, and hit "Run research". Watch the trace panel for each search and
page fetch as the agent works; the final report appears on the right as
soon as it's ready, with copy and download-as-markdown buttons.

You can also set the OpenAI model via `.env`:

```bash
# .env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

## Using the agent from Python without the web UI

```python
from agent import run_agent

report = run_agent("What are the tradeoffs of vector databases vs. graph databases for RAG?")
print(report)
```

Or consume the live event stream directly (this is what `app.py` does):

```python
from agent import run_agent_stream

for event in run_agent_stream("your question", max_iterations=8):
    print(event["type"], event)
```

## A note on testing this in a sandboxed environment

This project was built and syntax-checked in a sandboxed cloud container
whose network access is restricted to an allowlist (package registries
only) — so live calls to DuckDuckGo and arbitrary web pages are blocked
there with `403 Forbidden` / `connect_rejected` errors. That's a property
of that sandbox, not a bug in the code: `web_search()` and `fetch_page()`
both catch these failures and return a graceful `..._error: ...` string
instead of crashing, but you'll only see real results once you run it
somewhere with normal internet access (your own machine).

## Ideas for extending it

- Swap `search_web` for a paid search API (Tavily, Serper, Bing) for more
  reliable results if DuckDuckGo rate-limits you.
- Add a `max_results` or `site:` filter as an argument the model can pass
  to `search_web` for more targeted queries.
- Cache fetched pages by URL so repeated runs on similar topics don't
  re-download the same sources.
- Persist past runs (SQLite or a JSON file) and add a history view to the UI.
- Log each run's full message trace to a file — useful both for debugging
  the agent's reasoning and as a demo artifact for a portfolio.
