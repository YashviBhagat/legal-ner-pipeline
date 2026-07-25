FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/

# Bake the fine-tuned model from the Hub into the image (fast cold starts)
RUN python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('Yashvii16/legal-ner-model', local_dir='/app/legal-ner-model')"

ENV PYTHONPATH=/app/src
ENV MODEL_PATH=/app/legal-ner-model
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]