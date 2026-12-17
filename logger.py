import joblib
import ollama
import pandas as pd
from pydantic import BaseModel

import db

class WorkoutLog(BaseModel):
    exercise: str
    sets: int
    reps: int
    weight_kg: float
    sleep_hours: float
    soreness: int
    notes: str


def extract_workout(user_text: str) -> WorkoutLog:
        system_rules = """
    You extract workout logs into JSON.
    Return ONLY valid JSON with these exact keys:
    exercise (string), sets (int), reps (int), weight_kg (float),
    sleep_hours (float), soreness (int 1-10), notes (string).
    If sleep_hours is not mentioned, use 7.0. If soreness is not mentioned, use 5.
    """ 

        response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": system_rules},
            {"role": "user", "content": user_text},
        ],
        format="json",
        options={"temperature": 0.0, "num_ctx": 1024},
    )
        return WorkoutLog.model_validate_json(response["message"]["content"])   

db.init_db()



recent = db.get_recent_workouts(limit=1)
if recent:
        prev = recent[0]
        yesterday_volume = prev[3] * prev[4] * prev[5]
else:
        yesterday_volume = 1500.0


user_text = input("Log your workout in plain English:\n> ")

data = extract_workout(user_text)
clean_exercise = data.exercise.strip().lower().replace(" ", "_")

db.log_workout(
        clean_exercise,
        data.sets,
        data.reps,
        data.weight_kg,
        data.sleep_hours,
        data.soreness,
        data.notes,
    )
level, xp, streak = db.get_player_stats()

ml_model = joblib.load("readiness_model.joblib")
today_features = pd.DataFrame([{
        "sleep_hours": data.sleep_hours,
        "soreness": data.soreness,
        "yesterday_volume": yesterday_volume,
        "days_since_rest": min(streak, 6),
    }])


readiness_prob = ml_model.predict_proba(today_features)[0][1]
readiness_score = round(readiness_prob * 100, 1)


print("\n=== LEVELUP REPORT ===")
print(f"Logged: {clean_exercise} ({data.sets}x{data.reps} @ {data.weight_kg} kg)")
print(f"Notes: {data.notes}")
print(f"RPG Stats -> Level: {level} | XP: {xp} (+25 XP!) | Streak: {streak} days")
print(f"ML Readiness Score: {readiness_score}/100")