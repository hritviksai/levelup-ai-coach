import asyncio
import os
import sys

import streamlit as st
from google import genai
from google.genai import types
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

import db

# 1. Configure browser tab & make sure SQLite tables exist
st.set_page_config(page_title="LevelUp AI Coach", page_icon="⚔️", layout="wide")
db.init_db()


def mcp_tools_to_gemini(menu_tools) -> types.Tool:
    """Converts MCP tool schemas directly into a native Google Gemini Tool object."""
    declarations = []
    for tool in menu_tools:
        declarations.append(
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description or "",
                parameters_json_schema=tool.input_schema,
            )
        )
    return types.Tool(function_declarations=declarations)


async def run_coach_turn(chat_history: list[dict], api_key: str) -> tuple[str, list[str]]:
    """Connects to mcp_server.py and runs one multi-step Gemini agent turn."""
    client = genai.Client(api_key=api_key)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"],
    )

    tools_used = []
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            menu = await session.list_tools()
            gemini_tools = mcp_tools_to_gemini(menu.tools)

            config = types.GenerateContentConfig(
                system_instruction=(
                    "You are LevelUp, an RPG fitness coach AI Agent.\n"
                    "Rules:\n"
                    "1. Never guess stats, scores, or exercises from memory.\n"
                    "2. For level/XP/streak, call get_rpg_stats.\n"
                    "3. If sleep or soreness is mentioned, call check_readiness.\n"
                    "4. If pain, tightness, or recovery/workout advice is needed, call search_fitness_guides.\n"
                    "5. If the user logs a workout, call log_new_workout."
                ),
                tools=[gemini_tools],
                temperature=0.2,
            )

            # Gemini calls the AI's role "model" (instead of "assistant")
            contents = []
            for msg in chat_history:
                role = "model" if msg["role"] == "assistant" else "user"
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

            for step in range(5):
                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=contents,
                        config=config,
                    )
                except Exception as e:
                    return f"Gemini API Error: {e}", tools_used

                # Keep the raw candidate content intact so Gemini remembers its tool thought_signature
                contents.append(response.candidates[0].content)

                if response.function_calls:
                    tool_parts = []
                    for call in response.function_calls:
                        tool_name = call.name
                        tool_args = dict(call.args or {})
                        tools_used.append(f"{tool_name}({tool_args})")

                        result = await session.call_tool(tool_name, arguments=tool_args)
                        tool_parts.append(
                            types.Part.from_function_response(
                                name=tool_name,
                                response={"result": result.content[0].text},
                                id=call.id,
                            )
                        )
                    contents.append(types.Content(role="user", parts=tool_parts))
                else:
                    return response.text or "Done!", tools_used

    return "Reached max tool steps—please try rephrasing.", tools_used


# --- SIDEBAR: Live RPG Character Sheet ---
with st.sidebar:
    st.header("⚔️ Player Stats")
    level, xp, streak = db.get_player_stats()
    st.metric("Level", level)
    st.metric("Total XP", xp)
    st.progress((xp % 100) / 100)
    st.caption(f"{xp % 100} / 100 XP to next level")
    st.metric("Active Streak", f"{streak} days")

    st.divider()
    st.subheader("Recent Workouts")
    recent = db.get_recent_workouts(limit=5)
    if recent:
        for w in recent:
            st.write(f"• **{w[2]}** ({w[3]}x{w[4]} @ {w[5]}kg) — {w[1]}")
    else:
        st.caption("No workouts logged yet.")


# --- MAIN PAGE: AI Coach Chat ---
st.title("⚔️ LevelUp AI Fitness Coach")
st.caption("Powered by Classic ML + ChromaDB RAG + MCP + Google AI Studio")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("tools"):
            st.caption("Tools used: " + " | ".join(msg["tools"]))

user_input = st.chat_input("Log a workout or ask for coaching (e.g. 'did bench 3x8 at 65kg, slept 7h, soreness 3')")

if user_input:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("Missing GEMINI_API_KEY! Set it in your terminal or Secrets first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Coach is thinking & checking your MCP tools..."):
            reply, used_tools = asyncio.run(run_coach_turn(st.session_state.messages, api_key))
        st.markdown(reply)
        if used_tools:
            st.caption("Tools used: " + " | ".join(used_tools))

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "tools": used_tools,
    })
    st.rerun()