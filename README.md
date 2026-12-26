# LevelUp — Autonomous Gamified AI Fitness & Training Coach

An end-to-end AI/ML engineering project combining **Classic Machine Learning**, **Local & Cloud LLMs**, **Metadata-Filtered RAG**, **Model Context Protocol (MCP)**, **Autonomous Agents**, **Scheduled Automation**, **QLoRA Fine-Tuning**, **FastAPI REST APIs**, and **Docker**.

- **Live Web App (Render Docker):** **[https://levelup-ai-coach.onrender.com](https://levelup-ai-coach.onrender.com)** *(free tier may take ~30–45s to wake from sleep)*
- **Interactive API Docs:** **[https://levelup-ai-coach.onrender.com/docs](https://levelup-ai-coach.onrender.com/docs)**
- **Fine-Tuned Model (Hugging Face):** **[Hritsss/levelup-qwen-1.5b-gguf](https://huggingface.co/Hritsss/levelup-qwen-1.5b-gguf)**

## Architecture

| Layer | File | What It Does |
| :--- | :--- | :--- |
| **1. Database & RPG Engine** | `db.py` | SQLite storage for workouts & RPG stats (`Level`, `XP`, and self-healing consecutive-day `Streak`). |
| **2. Classic ML Predictor** | `readiness_model.py` | Trains a 100-tree `RandomForestClassifier` (`scikit-learn` + `pandas` + `numpy`) on sleep, soreness, volume, and rest days to score Readiness (`0–100`). |
| **3. LLM Translator** | `logger.py`, `llm_test.py` | Uses local Ollama (`llama3.2`) + `pydantic` to parse natural workout text into validated database records. |
| **4. Vector DB & RAG** | `rag_knowledge.py` | Persistent `chromadb` store (`all-MiniLM-L6-v2` embeddings) with `body_part` metadata filtering for grounded recovery advice. |
| **5. MCP Server & Client** | `mcp_server.py`, `test_mcp.py` | Exposes SQLite, ML Readiness, and RAG search as standardized `stdio` MCP tools (`MCPServer` / `ClientSession`). |
| **6. Autonomous AI Agent** | `agent.py` | Pure-Python multi-step tool-calling loop with conversation memory and loop guards. |
| **7. Headless Automation** | `auto_briefing.py` | Non-interactive MCP workflow generating `daily_briefing.md`, schedulable via Windows Task Scheduler. |
| **8. QLoRA Fine-Tuning** | `prepare_finetune_data.py`, `train_qlora.py`, `Modelfile` | Generates 100 `.jsonl` chat pairs (`80` train / `20` val), fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` with 4-bit QLoRA, and deploys to local Ollama (`levelup-qwen`). |
| **9. Evaluation Suite** | `eval_parser.py` | Benchmarks base `llama3.2` (3B) vs. fine-tuned `levelup-qwen` (1.5B) on 20 unseen validation examples. |
| **10. REST API Backend** | `api.py` | FastAPI backend exposing `GET /api/stats`, `POST /api/readiness`, and `POST /api/chat` (connecting `google-genai` Gemini to `mcp_server.py`). |
| **11. Gaming RPG Frontend** | `static/index.html` | Dark-mode RPG dashboard with XP progress bar, Volume chart, Quick Quests, AI Coach chat, and live ML Readiness sliders. |
| **12. Container & Hosting** | `Dockerfile`, `.dockerignore` | Packages the Python 3.12 Linux environment, pre-trained `.joblib`, and ChromaDB embeddings for consistent cloud deployment on Render. |

## Observed Results & Benchmarks

- **ML Readiness Classifier (`readiness_model.py`):** `97.5%` accuracy on unseen 20% test split (top features: `soreness`, `sleep_hours`).
- **QLoRA Fine-Tuning (`Qwen/Qwen2.5-1.5B-Instruct`, 5 epochs on Colab T4):**
  - Training Loss: `1.598` → `0.331`
  - Validation Loss: `1.214` → `0.358`
  - Mean Token Accuracy: `77.0%` → `91.7%`
- **Parser Evaluation (`eval_parser.py` on 20 unseen validation examples):**
  - `llama3.2` (3B, detailed rules + JSON mode): `100%` Schema Valid | `90%` Numbers | `65%` `snake_case` | `70%` Clean Notes
  - `levelup-qwen` (1.5B, 1-sentence prompt + JSON mode): `85%` Schema Valid | `70%` Numbers | `75%` `snake_case` | `85%` Clean Notes *(3 validation failures occurred solely because `notes` was wrapped in a 1-item list `["lower back tight"]` instead of a string—a great example of why evaluation suites catch post-quantization edge cases!)*

## Pre-Trained Model Weights (Hugging Face)

GitHub rejects files larger than 100 MB, so the `1.65 GB` fine-tuned `levelup-qwen.gguf` (`Q8_0`) model is hosted on Hugging Face Hub instead:
👉 **[Hritsss/levelup-qwen-1.5b-gguf](https://huggingface.co/Hritsss/levelup-qwen-1.5b-gguf)**

---

## Path A: Quick Start (Use Pre-Trained Model Directly — No Training Needed)

Use this path if you just want to run **LevelUp** right away using the published fine-tuned model.

1. **Clone the repo & create a Python 3.12 virtual environment:**
   *(Keeps all project libraries isolated without affecting your system Python.)*
   ```powershell
   git clone https://github.com/hritviksai/levelup-ai-coach.git
   cd levelup-ai-coach
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Download & register the models in Ollama:**
   *(Pulls `llama3.2` for multi-tool Agent chat, and downloads your fine-tuned `levelup-qwen` from Hugging Face so it runs locally without retraining.)*
   - **Option 1 (Fastest — Direct via Ollama):**
     ```powershell
     ollama pull llama3.2
     ollama pull hf.co/Hritsss/levelup-qwen-1.5b-gguf
     ollama cp hf.co/Hritsss/levelup-qwen-1.5b-gguf levelup-qwen
     ```
     *(Why `ollama cp`? It aliases the long Hugging Face name to `levelup-qwen` so `eval_parser.py` finds it automatically!)*
   - **Option 2 (Download file directly from Hugging Face):**
     Download `levelup-qwen.gguf` from **[Hritsss/levelup-qwen-1.5b-gguf](https://huggingface.co/Hritsss/levelup-qwen-1.5b-gguf)** (`Files and versions` tab) into this folder, then register it with the included `Modelfile`:
     ```powershell
     ollama create levelup-qwen -f Modelfile
     ```
3. **Generate local ML & Vector DB state:**
   *(Trains the local Random Forest `.joblib` and embeds the 6 sports-science guides into `chroma_db/`—takes ~15 seconds once.)*
   ```powershell
   python readiness_model.py
   python rag_knowledge.py
   ```
4. **Run the AI Coach Agent, Automation, or Benchmark:**
   - **Interactive AI Agent** *(chats with you and calls SQLite, ML, and RAG tools autonomously via MCP)*:
     ```powershell
     python agent.py
     ```
   - **Automated Morning Briefing** *(runs headlessly without typing and saves `daily_briefing.md`)*:
     ```powershell
     python auto_briefing.py
     ```
   - **Parser Benchmark** *(compares `llama3.2` vs. your fine-tuned `levelup-qwen` on 20 unseen validation examples)*:
     ```powershell
     python eval_parser.py
     ```
   - **Web UI + REST API Locally** *(requires a free `GEMINI_API_KEY` from Google AI Studio)*:
     ```powershell
     $env:GEMINI_API_KEY = "YOUR_GEMINI_KEY"
     uvicorn api:app --reload
     ```
     Open `http://127.0.0.1:8000` for the Gaming UI, or `http://127.0.0.1:8000/docs` for Swagger API docs.
   - **Run Inside Docker Locally**:
     ```powershell
     docker build -t levelup-coach .
     docker run --rm -p 8000:8000 -e GEMINI_API_KEY="YOUR_GEMINI_KEY" levelup-coach
     ```

---

## Path B: Build & Learn Every Step Yourself (Full Walkthrough)

Follow this order (after completing **Step 1** and `ollama pull llama3.2` from **Step 2** above) if you want to understand **why** each layer exists and build/train everything from scratch.

1. **Database & RPG Engine (`python db.py`):**
   - *Why:* Python variables vanish when a script ends. `sqlite3` saves workouts permanently to `levelup.db`, awards `+25 XP`, and computes a self-healing consecutive-day streak.
2. **Classic ML Readiness Predictor (`python readiness_model.py`):**
   - *Why:* LLMs are weak at numerical trend math. This generates 200 days of training data (`numpy` + `pandas`), splits 80/20 to prevent overfitting, trains a 100-tree `RandomForestClassifier` (`scikit-learn`), and saves `readiness_model.joblib`.
3. **LLM Fundamentals (`python llm_test.py`):**
   - *Why:* Demonstrates next-token prediction, `temperature=0.0` vs `0.9`, JSON mode, and `pydantic` type validation before wiring it into the app.
4. **Natural-Language Workout Logger (`python logger.py`):**
   - *Why:* Connects all 3 earlier pieces—turns messy plain English into clean `WorkoutLog` JSON, logs to `levelup.db`, and predicts your ML Readiness Score.
5. **Vector DB & Filtered RAG (`python rag_knowledge.py`):**
   - *Why:* Prevents LLM hallucinations by storing trusted sports-science guides in `chromadb` (`all-MiniLM-L6-v2` embeddings) with `body_part` metadata filtering (`where=`) and grounded generation.
6. **MCP Server & Client Test (`python test_mcp.py`):**
   - *Why:* Wraps SQLite, ML Readiness, and RAG inside `mcp_server.py` (`MCPServer`) over `stdio` so any AI client can discover and call tools safely using a universal protocol.
7. **Autonomous AI Agent (`python agent.py`):**
   - *Why:* Replaces hardcoded tool calls with a multi-step reasoning loop (`think -> call MCP tool -> observe -> repeat`, capped at 5 steps) with conversation memory.
8. **Headless Automation (`python auto_briefing.py`):**
   - *Why:* Runs a deterministic non-interactive MCP workflow once, saves `daily_briefing.md`, and can be triggered daily via Windows Task Scheduler (`schtasks`).
9. **QLoRA Fine-Tuning (`python prepare_finetune_data.py` & `train_qlora.py`):**
   - *Why:* Prompting a base 3B model isn't always consistent on strict `snake_case` and empty `notes`. `prepare_finetune_data.py` builds 100 `.jsonl` chat examples (`80` train / `20` val), and `train_qlora.py` fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` in 4-bit on a >=12 GB GPU (e.g., Google Colab free T4), which is then merged and exported to `levelup-qwen.gguf` (`q8_0`) for local Ollama via `Modelfile`.
10. **Evaluation Benchmark (`python eval_parser.py`):**
    - *Why:* Measures real accuracy on the 20 unseen validation examples (`Valid JSON`, `Exact Numbers`, `Exact snake_case`, `Clean Notes`) instead of guessing whether fine-tuning helped.
11. **FastAPI REST Backend + Gaming RPG Frontend (`api.py` & `static/index.html`):**
    - *Why:* Turns the terminal agent into a real web service (`GET /api/stats`, `POST /api/readiness`, `POST /api/chat`) using Google AI Studio (`google-genai`) + MCP so it runs on lightweight cloud servers without needing a local GPU.
12. **Containerization & Cloud Hosting (`Dockerfile` & `.dockerignore`):**
    - *Why:* Packages Python 3.12, dependencies, `readiness_model.joblib`, and `chroma_db/` into a single reproducible Linux image deployed live on Render.
