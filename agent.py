"""
Research Assistant Agent
========================
Give it a topic or question; it autonomously searches the web, reads and
summarizes sources, decides whether it has enough information, and produces
a final synthesized report with citations.

Usage:
    python agent.py "What are the tradeoffs of vector databases vs. graph databases for RAG?"
    python agent.py "your topic" --max-iterations 8 --output report.md
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from tools import web_search, fetch_page

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_ITERATIONS_DEFAULT = 6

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


def run_agent(question: str, max_iterations: int = MAX_ITERATIONS_DEFAULT, verbose: bool = True) -> str:
    client = OpenAI()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for i in range(max_iterations):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        message = response.choices[0].message

        if not message.tool_calls:
            # No tool call -> the model is giving its final answer.
            return message.content

        # Record the assistant's tool-call turn, then run each tool and
        # append its result before looping back.
        messages.append(message.model_dump(exclude_none=True))

        for tool_call in message.tool_calls:
            name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}

            if verbose:
                arg_preview = json.dumps(arguments)
                print(f"  [round {i+1}] {name}({arg_preview})", file=sys.stderr)

            result = call_tool(name, arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False)
                    if not isinstance(result, str)
                    else result,
                }
            )

    # Hit the iteration cap: force a final answer with whatever's in context,
    # without letting it call more tools.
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
    return response.choices[0].message.content


def main():
    parser = argparse.ArgumentParser(description="Research assistant agent")
    parser.add_argument("question", nargs="?", help="The research topic or question")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS_DEFAULT,
        help=f"Max search/fetch rounds before forcing a final answer (default {MAX_ITERATIONS_DEFAULT})",
    )
    parser.add_argument("--output", help="Save the final report to this file (markdown)")
    parser.add_argument("--quiet", action="store_true", help="Suppress tool-call progress logging")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export OPENAI_API_KEY in your shell.",
            file=sys.stderr,
        )
        sys.exit(1)

    question = args.question or input("Research question: ").strip()
    if not question:
        print("No question given.", file=sys.stderr)
        sys.exit(1)

    report = run_agent(question, max_iterations=args.max_iterations, verbose=not args.quiet)

    print("\n" + report)

    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"\n[saved to {args.output}]", file=sys.stderr)


if __name__ == "__main__":
    main()
