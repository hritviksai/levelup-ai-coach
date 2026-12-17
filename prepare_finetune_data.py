import json
import random

random.seed(42)

SYSTEM_PROMPT = "Extract the workout log into strict JSON with snake_case exercise name."

# 1. Realistic gym variations to generate clean training pairs
exercises = [
    ("bench press", "bench_press"),
    ("squats", "squats"),
    ("bicep curls", "bicep_curls"),
    ("lateral raise", "lateral_raise"),
    ("leg extension", "leg_extension"),
    ("incline dumbbell press", "incline_dumbbell_press"),
    ("deadlift", "deadlift"),
    ("shoulder press", "shoulder_press"),
    ("lat pulldown", "lat_pulldown"),
    ("romanian deadlift", "romanian_deadlift"),
]

patterns = [
    # (text_template, sets, reps, weight, sleep, soreness, notes)
    ("did {ex} 3x8 at 60kg, slept 7.5 hours, soreness 4, felt strong", 3, 8, 60.0, 7.5, 4, "felt strong"),
    ("{ex} 4*10 @ 25kg, 6h sleep, soreness 6", 4, 10, 25.0, 6.0, 6, ""),
    ("hit {ex} for 3 sets of 12 reps with 15.5 kg", 3, 12, 15.5, 7.0, 5, ""),
    ("slept 5 hours, did {ex} 4x6 at 80kg, soreness 8, felt tight", 4, 6, 80.0, 5.0, 8, "felt tight"),
    ("{ex} 5x5 90kg, slept 8 hours, soreness 2, easy session", 5, 5, 90.0, 8.0, 2, "easy session"),
    ("quick {ex} 3x15 at 12kg, no soreness", 3, 15, 12.0, 7.0, 1, ""),
    ("4 sets 12 reps of {ex} at 42.5kg, slept 6.5h, soreness 3", 4, 12, 42.5, 6.5, 3, ""),
    ("did {ex} 2x6 100kg, soreness is 9, lower back tight", 2, 6, 100.0, 7.0, 9, "lower back tight"),
    ("today {ex} 5*3 @ 75kg, slept 8.5 hours", 5, 3, 75.0, 8.5, 5, ""),
    ("light {ex} 3x20 with 17.5 kg, left knee ached", 3, 20, 17.5, 7.0, 5, "left knee ached"),
]

# 2. Build all (6 exercises x 6 patterns = 36) clean training examples
dataset = []
for raw_name, clean_name in exercises:
    for template, sets, reps, weight, sleep, soreness, notes in patterns:
        user_text = template.format(ex=raw_name)
        ideal_output = {
            "exercise": clean_name,
            "sets": sets,
            "reps": reps,
            "weight_kg": weight,
            "sleep_hours": sleep,
            "soreness": soreness,
            "notes": notes,
        }
        example = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": json.dumps(ideal_output)},
            ]
        }
        dataset.append(example)

# 3. Shuffle and split 80% Train / 20% Validation
random.shuffle(dataset)
split_idx = int(len(dataset) * 0.8)
train_data = dataset[:split_idx]
val_data = dataset[split_idx:]


def save_jsonl(filename: str, rows: list[dict]):
    with open(filename, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


save_jsonl("levelup_train.jsonl", train_data)
save_jsonl("levelup_val.jsonl", val_data)

print(f"Created {len(train_data)} training examples -> levelup_train.jsonl")
print(f"Created {len(val_data)} validation examples -> levelup_val.jsonl")
print("\nSample training line:\n", json.dumps(train_data[0], indent=2))