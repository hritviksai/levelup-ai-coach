import ollama
from pydantic import BaseModel


prompt = "Give me a one sentence motivational gym quote."

print("--- Temperature 0.0 (Run twice — should be identical!) ---")
for i in range(2):
    res = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )
    print(f"Run {i+1}:", res["message"]["content"])

print("\n--- Temperature 0.9 (Run twice — should be different!) ---")

for i in range(2):
    res = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.9, "num_ctx": 1024},
    )
    print(f"Run {i+1}:", res["message"]["content"])


class WorkoutLog(BaseModel):
    exercise: str
    sets: int
    reps: int
    weight_kg: float
    sleep_hours: float
    soreness: int
    notes: str


messy_input = "Slept 5.5 hours. Did bench press 3x8 at 60kg, soreness around 7, left shoulder felt tight."  

system_rules = """
You extract workout logs into JSON.
Return ONLY valid JSON with these exact keys:
exercise (snake_case string), sets (int), reps (int), weight_kg (float), sleep_hours (float), soreness (int 1-10), notes (string).
"""

response = ollama.chat(
    model="llama3.2",
    messages=[
        {"role": "system", "content": system_rules},
        {"role": "user", "content": messy_input},
    ],
    format="json",
    options={"temperature": 0.0,},
)


raw_json = response["message"]["content"]
print("\nRaw JSON string from LLM:\n", raw_json)

clean_data = WorkoutLog.model_validate_json(raw_json)

print("Exercise:", clean_data.exercise)
print("Volume (sets * reps * kg):", clean_data.sets * clean_data.reps * clean_data.weight_kg)