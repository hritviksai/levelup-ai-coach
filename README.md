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

## Step-by-Step Guide to Run Everything

> **Note on Model Weights (`levelup-qwen.gguf`):** GitHub rejects files larger than 100 MB, so the `1.65 GB` fine-tuned `levelup-qwen.gguf` file is excluded via `.gitignore`. You can run Steps 1–7 immediately using `llama3.2`, or recreate `levelup-qwen` yourself in Step 8 using the included `levelup_train.jsonl` and `train_qlora.py`!

### 1. Clone & Set Up Python 3.12 Environment
```powershell
git clone https://github.com/hritviksai/levelup-ai-coach.git
cd levelup-ai-coach
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Install Ollama & Pull Base LLM
Install [Ollama](https://ollama.com/), make sure it is running, and pull `llama3.2`:
```powershell
ollama pull llama3.2
```

### 3. Initialize the SQLite Database & RPG Stats
Creates `levelup.db` (`workouts` + `player_stats` tables):
```powershell
python db.py
```

### 4. Train the Classic ML Readiness Predictor
Trains the 100-tree Random Forest and saves `readiness_model.joblib`:
```powershell
python readiness_model.py
```

### 5. Build the Vector DB & Test Filtered RAG
Creates `chroma_db/`, embeds the 6 sports-science guides locally (`all-MiniLM-L6-v2`), and runs a grounded RAG coaching query:
```powershell
python rag_knowledge.py
```

### 6. Run the Natural-Language Workout Logger
Parses plain English into `WorkoutLog` via `llama3.2` + `pydantic`, saves to SQLite, awards `+25 XP`, and scores readiness:
```powershell
python logger.py
```

### 7. Test the MCP Server & Client
Launches `mcp_server.py` over `stdio`, lists all 4 MCP tools, and executes test tool calls:
```powershell
python test_mcp.py
```

### 8. Run the Autonomous AI Agent (Interactive Chat)
Starts the multi-step tool-calling agent connected to `mcp_server.py` (`type 'quit' to exit`):
```powershell
python agent.py
```

### 9. Run Headless Daily Briefing Automation
Runs the deterministic MCP workflow once and generates `daily_briefing.md` (can be scheduled daily via Windows Task Scheduler):
```powershell
python auto_briefing.py
```

### 10. (Optional) Fine-Tune Qwen with QLoRA & Run Benchmark
1. Regenerate or inspect the dataset (`80` train / `20` validation `.jsonl` pairs):
   ```powershell
   python prepare_finetune_data.py
   ```
2. Run `train_qlora.py` on a GPU with >=12 GB VRAM (e.g., Google Colab free T4 GPU) to train `./levelup_adapter`.
3. Merge the LoRA adapter into 16-bit `Qwen/Qwen2.5-1.5B-Instruct`, convert to `levelup-qwen.gguf` (`q8_0`) via `llama.cpp`'s `convert_hf_to_gguf.py`, place it in this folder, and register it in Ollama:
   ```powershell
   ollama create levelup-qwen -f Modelfile
   ```
4. Benchmark `llama3.2` vs. `levelup-qwen` on the 20 unseen validation examples:
   ```powershell
   python eval_parser.py
   ```
