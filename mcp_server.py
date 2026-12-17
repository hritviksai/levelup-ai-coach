import joblib
import pandas as pd
from mcp.server.mcpserver import MCPServer

import db
import rag_knowledge

# 1. Create the Kitchen (MCP Server) named "LevelUp"
mcp = MCPServer("LevelUp")

# 2. Load the saved ML brain once when the server starts
ml_model = joblib.load("readiness_model.joblib")


@mcp.tool()
def get_rpg_stats() -> str:
    """Get the player's current RPG Level, XP, and consecutive workout streak."""
    db.init_db()
    level, xp, streak = db.get_player_stats()
    return f"Current Level: {level}, Total XP Earned: {xp}, Active Streak: {streak} days"

@mcp.tool()
def check_readiness(
    sleep_hours: float,
    soreness: int,
    yesterday_volume: float = 1500.0,
    days_since_rest: int = 1,
) -> str:
    """
    Predicts the player's ML Readiness Score (0 to 100) using sleep, soreness (1-10),
    yesterday's training volume, and consecutive days since rest.
    """
    features = pd.DataFrame([{
        "sleep_hours": sleep_hours,
        "soreness": soreness,
        "yesterday_volume": yesterday_volume,
        "days_since_rest": min(days_since_rest, 6),
    }])
    prob = ml_model.predict_proba(features)[0][1]
    score = round(prob * 100, 1)
    advice = "Push Hard" if score >= 50 else "Take a Recovery Day"
    return f"ML Readiness Score: {score}/100 ({advice})"


@mcp.tool()
def search_fitness_guides(query: str, body_part: str | None = None) -> str:
    """
    Searches the trusted sports-science RAG knowledge base for mobility or recovery advice.
    Optional body_part filter can be: 'legs', 'shoulder', 'back', or 'general'.
    """
    guides = rag_knowledge.retrieve_advice(query, n_results=2, body_part=body_part)
    return "- " + "\n- ".join(guides)


@mcp.tool()
def log_new_workout(
    exercise: str,
    sets: int,
    reps: int,
    weight_kg: float,
    sleep_hours: float = 7.0,
    soreness: int = 5,
    notes: str = "",
) -> str:
    """Saves a workout to the database and awards +25 RPG XP."""
    db.init_db()
    clean_exercise = exercise.strip().lower().replace(" ", "_")
    db.log_workout(clean_exercise, sets, reps, weight_kg, sleep_hours, soreness, notes)
    level, xp, streak = db.get_player_stats()
    return f"Logged {clean_exercise} ({sets}x{reps} @ {weight_kg}kg). New stats -> Level: {level}, XP: {xp}, Streak: {streak} days"


if __name__ == "__main__":
    # Run the server silently over stdio (waiting for an MCP Client to connect)
    mcp.run(transport="stdio")