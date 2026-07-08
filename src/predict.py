"""
Inference for the Legal NER pipeline.
Loads the fine-tuned LegalBERT model and extracts entities from raw contract text.

Usage as a module:
    from predict import predict_entities
    entities = predict_entities("contract text here...")

Usage from CLI:
    python predict.py "some contract text"
"""

import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

import config

# Model path: defaults to ../legal-ner-model relative to this file, overridable via env var
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "legal-ner-model")
MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)

# Load once at import time (so a server doesn't reload per request)
_tokenizer = None
_model = None

def _load():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        _model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH).eval()
    return _tokenizer, _model


def predict_entities(text, max_length=512, stride=128):
    """Take raw contract text, return {ENTITY: [extracted strings]}."""
    tokenizer, model = _load()

    enc = tokenizer(
        text,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        stride=stride,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    offset_mapping = enc.pop("offset_mapping")
    enc.pop("overflow_to_sample_mapping", None)

    with torch.no_grad():
        logits = model(input_ids=enc["input_ids"],
                       attention_mask=enc["attention_mask"]).logits
    predictions = logits.argmax(-1)

    spans = []
    for chunk_idx in range(predictions.shape[0]):
        for tok_idx in range(predictions.shape[1]):
            label = config.ID2LABEL[predictions[chunk_idx][tok_idx].item()]
            if label == "O":
                continue
            start, end = offset_mapping[chunk_idx][tok_idx].tolist()
            if start == end:
                continue
            spans.append((start, end, label))

    spans.sort()
    results = {entity: [] for entity in config.ENTITY_TO_CUAD}
    current_entity = current_start = current_end = None

    def flush():
        if current_entity is not None:
            snippet = text[current_start:current_end].strip()
            if snippet and snippet not in results[current_entity]:
                results[current_entity].append(snippet)

    for start, end, label in spans:
        entity = label[2:]
        if label.startswith("B-") or entity != current_entity:
            flush()
            current_entity, current_start, current_end = entity, start, end
        else:
            current_end = max(current_end, end)
    flush()

    return {k: v for k, v in results.items() if v}


if __name__ == "__main__":
    text = sys.argv[1] if len(sys.argv) > 1 else "No text provided."
    import json
    print(json.dumps(predict_entities(text), indent=2))