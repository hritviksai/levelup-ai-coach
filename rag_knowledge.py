import chromadb
import ollama

# 1. Connect to ChromaDB folder & collection
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(name="fitness_guides")


def init_knowledge_base():
    """Saves our 6 fitness guides into ChromaDB (safe to call multiple times)."""
    ids = ["guide_1", "guide_2", "guide_3", "guide_4", "guide_5", "guide_6"]

    documents = [
        "Quadriceps and hamstring tightness: perform 5 minutes of foam rolling, gentle walking lunges, and light bodyweight mobility before lifting.",
        "Rotator cuff and shoulder discomfort: avoid heavy overhead pressing, do band pull-aparts and external rotations to warm up the joint.",
        "Lower back stiffness: prioritize core bracing, cat-cow stretches, and swap heavy barbell squats for lighter goblet squats or resting.",
        "Low readiness and poor sleep under 6 hours: cut workout volume by 30 to 40 percent, focus on technique, and prioritize 8 hours of sleep tonight.",
        "High readiness progressive overload: when soreness is low and sleep is strong, add 2.5 kg or 1 to 2 reps on your main compound lift.",
        "DOMS muscle soreness recovery: light cardio like a 15 minute incline walk increases blood flow and speeds up muscle recovery without extra fatigue.",
    ]

    metadatas = [
        {"body_part": "legs", "category": "mobility"},
        {"body_part": "shoulder", "category": "mobility"},
        {"body_part": "back", "category": "mobility"},
        {"body_part": "general", "category": "recovery"},
        {"body_part": "general", "category": "training"},
        {"body_part": "general", "category": "recovery"},
    ]

    # Optimization: Only embed & upsert if collection is empty (saves time on future runs!)
    if collection.count() == 0:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)


def retrieve_advice(query: str, n_results: int = 2, body_part: str | None = None) -> list[str]:
    """R (Retrieve): Finds the top matching fitness guides by meaning."""
    init_knowledge_base()
    where_filter = {"body_part": body_part} if body_part else None

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
    )
    return results["documents"][0]


def ask_rag_coach(user_situation: str, readiness_score: float) -> str:
    """A + G (Augment + Generate): Combines retrieved guides + ML score and asks llama3.2."""
    # R: Retrieve top 2 relevant guides for the user's situation
    guides = retrieve_advice(user_situation, n_results=2)
    context_text = "\n- ".join(guides)

    # A: Augment the prompt with retrieved facts + ML Readiness Score
    system_prompt = f"""
    You are LevelUp, an RPG fitness coach.
    Use ONLY the Trusted Guides below to give advice. Do not invent random exercises.
    Give a short 3-sentence coaching plan and 1 daily RPG quest.

    Trusted Guides:
    - {context_text}
    """

    user_prompt = f"My ML Readiness Score is {readiness_score}/100. Situation: {user_situation}"

    # G: Generate the grounded coaching reply
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.3, "num_ctx": 1024},
    )
    return response["message"]["content"]


if __name__ == "__main__":
    test_situation = "I slept 5 hours and my right leg feels tight after leg extensions."
    print("--- Retrieved Guides (R) ---")
    for g in retrieve_advice(test_situation):
        print("*", g)

    print("\n--- Grounded AI Coach Plan (R + A + G) ---")
    print(ask_rag_coach(test_situation, readiness_score=2.0))