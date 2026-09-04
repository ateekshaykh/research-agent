"""
Discord front end for the research agent.
===========================================
Runs the same `run_agent()` loop from agent.py, triggered by a Discord
slash command instead of the CLI.

Usage in Discord, once the bot is running and invited to a server:
    /research question:<your question> max_iterations:<optional int>

Setup:
    1. Create an application + bot at https://discord.com/developers/applications
    2. Bot tab -> Reset Token -> copy it into .env as DISCORD_BOT_TOKEN
    3. OAuth2 -> URL Generator -> scopes: "bot" and "applications.commands",
       bot permissions: "Send Messages" -> open the generated URL to invite
       it to your server.
    4. python discord_bot.py
"""

import asyncio
import io
import os
import sys

import discord
from discord import app_commands
from dotenv import load_dotenv

from agent import run_agent, MAX_ITERATIONS_DEFAULT

load_dotenv()

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")

# Discord's hard cap on a single message's text content.
DISCORD_MESSAGE_LIMIT = 2000


class ResearchClient(discord.Client):
    def __init__(self):
        # No message-content intent needed -- slash commands don't require it.
        super().__init__(intents=discord.Intents.default())
        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self):
        await self.tree.sync()


client = ResearchClient()


@client.tree.command(name="research", description="Research a topic or question using web search")
@app_commands.describe(
    question="What do you want researched?",
    max_iterations=f"Max search/fetch rounds (default {MAX_ITERATIONS_DEFAULT})",
)
async def research(
    interaction: discord.Interaction,
    question: str,
    max_iterations: app_commands.Range[int, 1, 12] = MAX_ITERATIONS_DEFAULT,
):
    # Researching can take well over Discord's 3-second interaction timeout,
    # so acknowledge immediately and send the real answer as a follow-up.
    await interaction.response.defer(thinking=True)

    try:
        report = await asyncio.to_thread(
            run_agent, question, max_iterations=max_iterations, verbose=True
        )
    except Exception as e:
        await interaction.followup.send(f"Research failed: `{e}`")
        return

    await send_report(interaction, report)


async def send_report(interaction: discord.Interaction, report: str):
    if len(report) <= DISCORD_MESSAGE_LIMIT:
        await interaction.followup.send(report)
        return

    # Long report: attach it as a markdown file rather than spamming chunks.
    buf = io.BytesIO(report.encode("utf-8"))
    file = discord.File(buf, filename="report.md")
    preview = report[:1900] + "\n\n...(full report attached)"
    await interaction.followup.send(content=preview, file=file)


@client.event
async def on_ready():
    print(f"Logged in as {client.user} (id: {client.user.id})", file=sys.stderr)


def main():
    if not DISCORD_BOT_TOKEN:
        print(
            "DISCORD_BOT_TOKEN is not set. Add it to .env (see .env.example).",
            file=sys.stderr,
        )
        sys.exit(1)
    if not os.getenv("OPENAI_API_KEY"):
        print(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.",
            file=sys.stderr,
        )
        sys.exit(1)

    client.run(DISCORD_BOT_TOKEN)


if __name__ == "__main__":
    main()
