# 1. Start from an official minimal Linux image with Python 3.12 pre-installed
FROM python:3.12-slim

# 2. Set /app as the working folder inside the Linux container
WORKDIR /app

# 3. Copy requirements.txt first and install packages (Docker caches this layer!)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy your project code and static/index.html into /app
COPY . .

# 5. Pre-build the ML model & ChromaDB embeddings inside the container
RUN python readiness_model.py
RUN python -c "import rag_knowledge; rag_knowledge.retrieve_advice('warm up')"

# 6. Expose port 8000 (informational) and start FastAPI + Uvicorn
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
