"""
FastAPI service for the Legal NER pipeline.
Extracts key entities from legal contract text using fine-tuned LegalBERT.
"""

import sys
import os
from fastapi.responses import FileResponse, JSONResponse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from predict import predict_entities

app = FastAPI(
    title="Legal NER API",
    description="Extract parties, dates, governing law, and other key clauses from legal contracts using fine-tuned LegalBERT.",
    version="1.0.0",
)

MAX_CHARS = 100_000  # prevents request timeouts on CPU inference and abuse


class ContractRequest(BaseModel):
    text: str


class EntityResponse(BaseModel):
    entities: dict


@app.get("/")
def root():
    """Serve the web UI."""
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    return FileResponse(html_path)


@app.get("/info")
def info():
    """Service info as JSON (moved from root)."""
    return JSONResponse({
        "service": "Legal NER API",
        "model": "fine-tuned LegalBERT (nlpaueb/legal-bert-base-uncased)",
        "entities": ["PARTIES", "AGREEMENT_DATE", "EXPIRATION_DATE",
                     "GOVERNING_LAW", "ANTI_ASSIGNMENT", "RENEWAL_TERM"],
    })


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=EntityResponse)
def predict(request: ContractRequest):
    text = request.text
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if len(text) > MAX_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Text too long ({len(text)} chars). Maximum is {MAX_CHARS}.",
        )
    entities = predict_entities(text)
    return {"entities": entities}