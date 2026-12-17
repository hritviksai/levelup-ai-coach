# LevelUp — Autonomous Gamified AI Fitness & Training Coach

An end-to-end AI/ML engineering project combining **Classic Machine Learning**, **Local LLMs**, **Metadata-Filtered RAG**, **Model Context Protocol (MCP)**, **Autonomous Agents**, **Scheduled Automation**, and **QLoRA Fine-Tuning**.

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

## Observed Results & Benchmarks

- **ML Readiness Classifier (`readiness_model.py`):** `97.5%` accuracy on unseen 20% test split (top features: `soreness`, `sleep_hours`).
- **QLoRA Fine-Tuning (`Qwen/Qwen2.5-1.5B-Instruct`, 5 epochs on Colab T4):**
  - Training Loss: `1.598` → `0.331`
  - Validation Loss: `1.214` → `0.358`
  - Mean Token Accuracy: `77.0%` → `91.7%`
- **Parser Evaluation (`eval_parser.py` on 20 unseen validation examples):**
  - `llama3.2` (3B, detailed rules + JSON mode): `100%` Schema Valid | `90%` Numbers | `65%` `snake_case` | `70%` Clean Notes
  - `levelup-qwen` (1.5B, 1-sentence prompt + JSON mode): `85%` Schema Valid | `70%` Numbers | `75%` `snake_case` | `85%` Clean Notes *(3 validation failures occurred solely because `notes` was wrapped in a 1-item list `["lower back tight"]` instead of a string—a great example of why evaluation suites catch post-quantization edge cases!)*

## Quick Setup (Local)

1. **Create a Python 3.12 virtual environment & install dependencies:**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Ensure Ollama is running** with `llama3.2` pulled (`ollama pull llama3.2`).
3. **Train the Classic ML Readiness model:**
   ```powershell
   python readiness_model.py
   ```
4. **Initialize the Vector DB knowledge base:**
   ```powershell
   python rag_knowledge.py
   ```
5. **Run the Interactive AI Agent:**
   ```powershell
   python agent.py
   ```
6. **Run the Automated Daily Briefing:**
   ```powershell
   python auto_briefing.py
   ```
