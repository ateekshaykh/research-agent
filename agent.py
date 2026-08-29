"""
Research Assistant Agent — core loop
=====================================
Given a topic or question, this autonomously searches the web, reads and
summarizes sources, decides whether it has enough information, and produces
a final synthesized report with citations.

This module exposes the agent loop as a generator (`run_agent_stream`) that
yields progress events as it works, so a caller (e.g. the FastAPI app in
`app.py`) can stream live updates to a UI. `run_agent` is a thin synchronous
wrapper around it for scripts/tests that just want the final report string.
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from tools import web_search, fetch_page

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_ITERATIONS_DEFAULT = 6
RESULT_PREVIEW_CHARS = 400

SYSTEM_PROMPT = """You are a careful research assistant agent. You answer the \
user's research question by actively gathering information with tools \
rather than relying on your own memory, since your memory may be out of \
date or wrong.

You have two tools:
- search_web(query): returns a list of {title, url, snippet} search results.
- fetch_page(url): downloads a URL and returns its main article text.

Work in this loop:
1. Decide what to search for. Prefer 2-4 short, specific queries over one \
broad query if the topic has multiple angles.
2. Look at search results and fetch the pages that seem most relevant, \
authoritative, and recent. Don't fetch every result -- 3 to 6 good pages \
across all your searches is usually enough.
3. After each round, ask yourself: do I have enough well-sourced \
information to fully answer the question? If not, search again to fill \
the specific gap that remains -- don't repeat a query you've already run.
4. Stop searching once you have enough. Do not exceed a reasonable number \
of tool calls; more searches are not automatically better than a focused \
set of good sources.

When you are ready to answer, respond with plain text (no tool call) \
containing the final report, formatted as:

## <Topic>

<A synthesized answer in a few clear paragraphs. Do not just list what \
each source said -- integrate the information and note where sources \
agree, disagree, or add different angles. Use inline citations like [1], \
[2] right after the claims they support.>

## Sources
[1] <title> -- <url>
[2] <title> -- <url>
...

Only cite sources you actually fetched or whose search snippet you relied \
on directly. If you couldn't find good information on some part of the \
question, say so plainly instead of guessing.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web and get back a list of results (title, url, snippet).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Download a URL and return its main readable article text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The URL to fetch."},
                },
                "required": ["url"],
            },
        },
    },
]

AVAILABLE_FUNCTIONS = {
    "search_web": web_search,
    "fetch_page": fetch_page,
}


def call_tool(name: str, arguments: dict):
    fn = AVAILABLE_FUNCTIONS.get(name)
    if fn is None:
        return f"error: unknown tool {name}"
    try:
        return fn(**arguments)
    except Exception as e:
        return f"error running {name}: {e}"


def _preview(result) -> str:
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    if len(text) > RESULT_PREVIEW_CHARS:
        text = text[:RESULT_PREVIEW_CHARS] + "…"
    return text


def run_agent_stream(question: str, max_iterations: int = MAX_ITERATIONS_DEFAULT):
    """
    Run the agent loop, yielding progress events as dicts:
      {"type": "status", "message": str}
      {"type": "tool_call", "round": int, "name": str, "args": dict}
      {"type": "tool_result", "round": int, "name": str, "preview": str}
      {"type": "final", "report": str}
      {"type": "error", "message": str}
    The generator always ends with either a "final" or an "error" event.
    """
    if not os.getenv("OPENAI_API_KEY"):
        yield {
            "type": "error",
            "message": "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.",
        }
        return

    client = OpenAI()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    yield {"type": "status", "message": f"Starting research on: {question}"}

    try:
        for i in range(max_iterations):
            yield {"type": "status", "message": f"Round {i + 1}: thinking…"}

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            message = response.choices[0].message

            if not message.tool_calls:
                yield {"type": "final", "report": message.content}
                return

            messages.append(message.model_dump(exclude_none=True))

            for tool_call in message.tool_calls:
                name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}

                yield {"type": "tool_call", "round": i + 1, "name": name, "args": arguments}

                result = call_tool(name, arguments)

                yield {
                    "type": "tool_result",
                    "round": i + 1,
                    "name": name,
                    "preview": _preview(result),
                }

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False)
                        if not isinstance(result, str)
                        else result,
                    }
                )

        # Hit the iteration cap: force a final answer with whatever's in
        # context, without letting it call more tools.
        yield {"type": "status", "message": "Search limit reached, writing final report…"}
        messages.append(
            {
                "role": "user",
                "content": (
                    "You've reached the search limit. Write the best final report "
                    "you can now, in the format described earlier, using only the "
                    "information already gathered above."
                ),
            }
        )
        response = client.chat.completions.create(model=MODEL, messages=messages)
        yield {"type": "final", "report": response.choices[0].message.content}
    except Exception as e:
        yield {"type": "error", "message": str(e)}


def run_agent(question: str, max_iterations: int = MAX_ITERATIONS_DEFAULT) -> str:
    """Run the agent to completion and return just the final report string."""
    report = None
    for event in run_agent_stream(question, max_iterations=max_iterations):
        if event["type"] == "final":
            report = event["report"]
        elif event["type"] == "error":
            raise RuntimeError(event["message"])
    return report or ""
