import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

import ollama
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

import db

# 1. Lock working folder to ...\Siu for background schedulers
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)


async def run_daily_briefing():
    # Step 1: Read latest workout & live streak directly from SQLite
    db.init_db()
    recent = db.get_recent_workouts(limit=1)
    _, _, live_streak = db.get_player_stats()

    if recent:
        w = recent[0]
        last_summary = f"{w[2]} ({w[3]}x{w[4]} @ {w[5]}kg) on {w[1]}"
        yesterday_volume = w[3] * w[4] * w[5]
        sleep_hours, soreness, notes = w[6], w[7], w[8]
    else:
        last_summary = "None yet"
        yesterday_volume, sleep_hours, soreness, notes = 1500.0, 7.0, 5, ""

    # Step 2: Call our 3 read-only MCP tools deterministically (no LLM guessing!)
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            stats_res = await session.call_tool("get_rpg_stats", arguments={})
            readiness_res = await session.call_tool(
                "check_readiness",
                arguments={
                    "sleep_hours": sleep_hours,
                    "soreness": soreness,
                    "yesterday_volume": yesterday_volume,
                    "days_since_rest": live_streak,
                },
            )
            guides_res = await session.call_tool(
                "search_fitness_guides",
                arguments={"query": f"sleep {sleep_hours} soreness {soreness} {notes}"},
            )

            stats_text = stats_res.content[0].text
            readiness_text = readiness_res.content[0].text
            guides_text = guides_res.content[0].text

    # Step 3: Hand verified facts to llama3.2 (NO tools= needed here!)
    prompt = (
        f"Player Stats: {stats_text}\n"
        f"Last Workout: {last_summary}\n"
        f"Readiness: {readiness_text}\n"
        f"Trusted Science Guides:\n{guides_text}\n\n"
        "Write a clean, short Morning Briefing using ONLY the facts above. "
        "Include: (1) Current Status summary, (2) 1 Main Quest, and (3) 1 Recovery Quest."
    )

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": "You are LevelUp, an RPG fitness coach. Stick strictly to the given facts."},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0.3, "num_ctx": 1024},
    )

    # Step 4: Save to daily_briefing.md
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    report = (
        f"# LevelUp Daily Briefing ({timestamp})\n\n"
        f"**Verified Data:** {stats_text} | {readiness_text}\n\n"
        f"{response.message.content}\n"
    )
    with open("daily_briefing.md", "w", encoding="utf-8") as f:
        f.write(report)

    print("Saved daily_briefing.md successfully!")


if __name__ == "__main__":
    asyncio.run(run_daily_briefing())