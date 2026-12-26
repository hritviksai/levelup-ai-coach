import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic import BaseModel

import db

# 1. Create the FastAPI application & ensure SQLite + ML model are ready
app = FastAPI(title="LevelUp AI Coach API")
db.init_db()
ml_model = joblib.load("readiness_model.joblib")


# 2. Pydantic schemas defining what JSON our POST endpoints accept
class ReadinessRequest(BaseModel):
    sleep_hours: float
    soreness: int
    yesterday_volume: float = 1500.0
    days_since_rest: int = 1


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


def get_rank_title(level: int) -> str:
    """Maps RPG level to a gaming rank title."""
    if level >= 8:
        return "Apex Monarch"
    if level >= 5:
        return "Shadow Striker"
    if level >= 3:
        return "Steel Vanguard"
    return "Iron Novice"


def mcp_tools_to_gemini(menu_tools) -> types.Tool:
    """Converts MCP tool schemas into a native Gemini Tool object."""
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
    server_params = StdioServerParameters(command=sys.executable, args=["mcp_server.py"])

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

            contents = []
            for msg in chat_history:
                role = "model" if msg["role"] == "assistant" else "user"
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

            for step in range(5):
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                    config=config,
                )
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


# --- REST API ENDPOINTS ---

@app.get("/")
def serve_home():
    """Serves our Gaming UI once created, or a status message for now."""
    ui_file = Path("static/index.html")
    if ui_file.exists():
        return FileResponse(ui_file)
    return {"message": "LevelUp REST API is running! Visit /docs to test endpoints."}


@app.get("/api/stats")
def get_stats():
    """Returns live RPG character stats and recent workouts as JSON."""
    level, xp, streak = db.get_player_stats()
    recent = db.get_recent_workouts(limit=8)
    workouts = [
        {
            "id": w[0],
            "date": w[1],
            "exercise": w[2],
            "sets": w[3],
            "reps": w[4],
            "weight_kg": w[5],
            "volume": round(w[3] * w[4] * w[5], 1),
            "sleep_hours": w[6],
            "soreness": w[7],
            "notes": w[8],
        }
        for w in recent
    ]
    return {
        "level": level,
        "rank": get_rank_title(level),
        "xp": xp,
        "xp_progress": xp % 100,
        "streak": streak,
        "workouts": workouts,
    }


@app.post("/api/readiness")
def predict_readiness(req: ReadinessRequest):
    """Runs our saved Random Forest ML model directly for live UI sliders."""
    features = pd.DataFrame([{
        "sleep_hours": req.sleep_hours,
        "soreness": req.soreness,
        "yesterday_volume": req.yesterday_volume,
        "days_since_rest": min(req.days_since_rest, 6),
    }])
    prob = ml_model.predict_proba(features)[0][1]
    score = round(prob * 100, 1)
    advice = "Push Hard" if score >= 50 else "Take a Recovery Day"
    return {"score": score, "advice": advice}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Runs one AI Coach turn via Gemini + MCP and returns the reply + tools used."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not set.")

    full_history = req.history + [{"role": "user", "content": req.message}]
    try:
        reply, tools_used = await run_coach_turn(full_history, api_key)
        return {"reply": reply, "tools_used": tools_used}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))