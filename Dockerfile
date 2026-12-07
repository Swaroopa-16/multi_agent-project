FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag_store.py seed_policies.py a2a_specialist_server.py workflow.py api_server.py app_ui.py ./
COPY n8n ./n8n

RUN mkdir -p /app/college_chroma

EXPOSE 8000 9999 7860

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]
