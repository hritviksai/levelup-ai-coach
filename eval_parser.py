import json
import ollama
from pydantic import BaseModel, ValidationError


class WorkoutLog(BaseModel):
    exercise: str
    sets: int
    reps: int
    weight_kg: float
    sleep_hours: float = 7.0
    soreness: int = 5
    notes: str = ""


def load_val_data(path: str = "levelup_val.jsonl") -> list[tuple[str, dict]]:
    """Reads the 20 unseen validation rows as (user_text, expected_dict) pairs."""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            user_text = row["messages"][1]["content"]
            expected = json.loads(row["messages"][2]["content"])
            samples.append((user_text, expected))
    return samples


def evaluate_model(model_name: str, system_prompt: str, use_json_format: bool):
    samples = load_val_data()
    total = len(samples)
    valid_schema = 0
    exact_numbers = 0
    exact_snake_case = 0
    exact_notes = 0

    for user_text, expected in samples:
        kwargs = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "options": {"temperature": 0.0, "num_ctx": 1024},
        }
        if use_json_format:
            kwargs["format"] = "json"

        raw = ollama.chat(**kwargs).message.content

        try:
            pred = WorkoutLog.model_validate_json(raw)
            valid_schema += 1
        except ValidationError as e:
            print(f"  [FAIL {model_name}]: {raw}")
            continue

        if (
            pred.sets == expected["sets"]
            and pred.reps == expected["reps"]
            and pred.weight_kg == expected["weight_kg"]
            and pred.sleep_hours == expected["sleep_hours"]
            and pred.soreness == expected["soreness"]
        ):
            exact_numbers += 1

        if pred.exercise == expected["exercise"]:
            exact_snake_case += 1

        if pred.notes == expected["notes"]:
            exact_notes += 1

    print(f"\n=== Benchmark: {model_name} ({total} unseen examples) ===")
    print(f"Valid JSON + Schema : {valid_schema}/{total} ({valid_schema/total*100:.0f}%)")
    print(f"Exact Numbers       : {exact_numbers}/{total} ({exact_numbers/total*100:.0f}%)")
    print(f"Exact snake_case    : {exact_snake_case}/{total} ({exact_snake_case/total*100:.0f}%)")
    print(f"Exact Clean Notes   : {exact_notes}/{total} ({exact_notes/total*100:.0f}%)")


if __name__ == "__main__":
    llama_rules = (
        "You extract workout logs into JSON. Return ONLY valid JSON with keys: "
        "exercise (snake_case string), sets (int), reps (int), weight_kg (float), "
        "sleep_hours (float), soreness (int 1-10), notes (string). "
        "If sleep_hours is not mentioned, use 7.0. If soreness is not mentioned, use 5. "
        "If no extra notes, use empty string."
    )
    qwen_rules = "Extract the workout log into strict JSON with snake_case exercise name."

    evaluate_model("llama3.2", llama_rules, use_json_format=True)
    evaluate_model("levelup-qwen", qwen_rules, use_json_format=True)   