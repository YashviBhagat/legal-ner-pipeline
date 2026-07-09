# Use a slim Python base image to keep the container small
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Install dependencies first (Docker caches this layer, so rebuilds are fast
# when only your code changes but requirements stay the same)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your application code and model into the container
COPY src/ ./src/
COPY app/ ./app/
COPY legal-ner-model/ ./legal-ner-model/

# Tell Python where to find your modules
ENV PYTHONPATH=/app/src
# Point predict.py at the model inside the container
ENV MODEL_PATH=/app/legal-ner-model

# Hugging Face Spaces expects the app on port 7860
EXPOSE 7860

# Start the FastAPI server with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]