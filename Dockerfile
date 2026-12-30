FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MODEL_CACHE=/models
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the models in: new replicas start quickly and need no internet access.
COPY rag/__init__.py rag/config.py rag/models.py rag/
RUN python -m rag.models
COPY rag rag
COPY lab lab
RUN useradd --uid 10001 app && chmod -R a+rX /models
USER 10001
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
