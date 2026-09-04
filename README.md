# Research Assistant Agent

Give it a topic or question. It autonomously:
1. Decides what to search for
2. Searches the web (DuckDuckGo, free, no API key)
3. Fetches and extracts the readable text of promising pages
4. Judges whether it has enough information, or searches again to fill a gap
5. Writes a final synthesized report with inline citations `[1]`, `[2]`, ...

This is a genuine agent loop, not a fixed pipeline: the model decides its own
next tool call each round based on what it has found so far, using OpenAI's
function calling.

## How it works

- `tools.py` — the two tools the agent can call: `web_search()` (DuckDuckGo,
  via the `ddgs` package) and `fetch_page()` (downloads a URL and extracts
  the main article text with `trafilatura`, stripping nav/ads/boilerplate).
- `agent.py` — the agent loop: sends the conversation + tool definitions to
  the OpenAI API, executes whatever tool calls come back, feeds the results
  in as `role: tool` messages, and repeats until the model responds with
  plain text instead of a tool call (its final report) or a max-iteration
  cap is hit.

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
python agent.py "What are the tradeoffs of vector databases vs. graph databases for RAG?"
```

Optional flags:

```bash
python agent.py "your topic" --max-iterations 8 --output report.md
```

- `--max-iterations` — cap on search/fetch rounds before the agent is forced
  to wrap up with whatever it has (default 6). Prevents runaway loops.
- `--output` — also save the final report to a markdown file.
- `--quiet` — hide the `[round N] tool_name(args)` progress lines printed to
  stderr as the agent works.

If you omit the question on the command line, it will prompt you for one.

## Running it as a Discord bot

`discord_bot.py` wraps the same `run_agent()` loop behind a `/research`
slash command.

1. Create an application at the
   [Discord Developer Portal](https://discord.com/developers/applications) ->
   **New Application**.
2. **Bot** tab -> **Reset Token** -> copy the token into `.env` as
   `DISCORD_BOT_TOKEN` (see `.env.example`).
3. **OAuth2 -> URL Generator** -> check scopes `bot` and
   `applications.commands`, and bot permission `Send Messages` -> open the
   generated URL to invite the bot to your server.
4. Install the extra dependency and run it:

   ```bash
   pip install -r requirements.txt
   python discord_bot.py
   ```

5. In your server, type `/research question:<your question>`. The bot
   defers its reply (research can take a while) then posts the report --
   as a normal message if it's short, or as an attached `report.md` if it's
   long, since Discord caps messages at 2000 characters.

The bot process needs to keep running for the slash command to work (run it
on a machine/server you leave on, e.g. a small VPS, Raspberry Pi, or a
background process on your own computer).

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
- Swap the CLI for a small Streamlit/FastAPI front end.
- Log each run's full message trace to a file — useful both for debugging
  the agent's reasoning and as a demo artifact for a portfolio.
