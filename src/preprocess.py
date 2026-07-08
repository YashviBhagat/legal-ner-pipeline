"""
Preprocessing: convert CUAD's question-answering format into BIO-tagged tokens
for Named Entity Recognition, using chunked tokenization with offset alignment.

Run from the project root:
    python src/preprocess.py

Output: data/processed/train.json and data/processed/val.json
"""

import json
import os
from collections import defaultdict

from datasets import load_dataset
from transformers import AutoTokenizer

import config  # our single source of truth (entities, labels, model name)


# Reverse map: CUAD category string -> our entity name
CUAD_TO_ENTITY = {cuad: entity for entity, cuad in config.ENTITY_TO_CUAD.items()}


def group_by_contract(split):
    """Collapse CUAD's ~41 rows-per-contract into one record per contract,
    holding all of OUR 10 entities' answer spans.

    Returns: {title: {"context": str, "entities": {ENTITY: [(text, start), ...]}}}
    """
    contracts = {}

    for row in split:
        question = row["question"]

        # Which of our 10 entities does this question ask about? (None = skip)
        matched_entity = None
        for cuad_cat, entity in CUAD_TO_ENTITY.items():
            if f'"{cuad_cat}"' in question:
                matched_entity = entity
                break
        if matched_entity is None:
            continue

        title = row["title"]
        if title not in contracts:
            contracts[title] = {"context": row["context"], "entities": defaultdict(list)}

        answers = row["answers"]
        for text, start in zip(answers["text"], answers["answer_start"]):
            contracts[title]["entities"][matched_entity].append((text, start))

    return contracts


def tokenize_and_align(context, entities, tokenizer, label2id,
                       max_length=512, stride=128):
    """Chunk a contract into overlapping windows and BIO-label every token.

    Returns a list of chunk dicts: {input_ids, attention_mask, labels}.
    """
    # CHUNKING: overflowing tokens + stride produce multiple overlapping windows
    encoding = tokenizer(
        context,
        return_offsets_mapping=True,     # each token's character range (for alignment)
        return_overflowing_tokens=True,  # CHUNKING: many 512-token windows
        stride=stride,                   # CHUNKING: overlap between windows
        max_length=max_length,
        truncation=True,
        padding="max_length",
    )

    # Flatten entity spans into (start_char, end_char, entity_name)
    spans = []
    for entity_name, span_list in entities.items():
        for text, start in span_list:
            spans.append((start, start + len(text), entity_name))

    chunks = []
    for chunk_idx in range(len(encoding["input_ids"])):
        offsets = encoding["offset_mapping"][chunk_idx]
        input_ids = encoding["input_ids"][chunk_idx]
        attention_mask = encoding["attention_mask"][chunk_idx]

        labels = ["O"] * len(offsets)

        for i, (tok_start, tok_end) in enumerate(offsets):
            if tok_start == tok_end:      # special tokens / padding -> ignore
                labels[i] = "IGNORE"
                continue
            # Overlap check against every entity span (same logic as the notebook)
            for span_start, span_end, entity_name in spans:
                if tok_start < span_end and tok_end > span_start:
                    prev_same = (
                        i > 0
                        and labels[i - 1] in (f"B-{entity_name}", f"I-{entity_name}")
                    )
                    labels[i] = f"I-{entity_name}" if prev_same else f"B-{entity_name}"
                    break

        label_ids = [-100 if lab == "IGNORE" else label2id[lab] for lab in labels]

        # Skip chunks that contain no entities at all (all O / ignore).
        # This reduces the flood of empty windows and balances the data a bit.
        if any(lid not in (-100, label2id["O"]) for lid in label_ids):
            chunks.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": label_ids,
            })

    return chunks


def process_split(split, tokenizer):
    """Group + tokenize + align an entire dataset split into a flat list of chunks."""
    contracts = group_by_contract(split)
    all_chunks = []
    for i, (title, record) in enumerate(contracts.items()):
        chunks = tokenize_and_align(
            record["context"], record["entities"],
            tokenizer, config.LABEL2ID,
        )
        all_chunks.extend(chunks)
        if (i + 1) % 50 == 0:
            print(f"  processed {i + 1}/{len(contracts)} contracts, "
                  f"{len(all_chunks)} chunks so far")
    return all_chunks


def main():
    print("Loading CUAD...")
    dataset = load_dataset("theatticusproject/cuad-qa", trust_remote_code=True)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    # CUAD gives train + test. We use its train, and carve a validation set from it.
    print("Processing training split...")
    train_chunks = process_split(dataset["train"], tokenizer)

    # 90/10 split for validation (keep CUAD's 'test' untouched for final eval later)
    split_at = int(len(train_chunks) * 0.9)
    train_out = train_chunks[:split_at]
    val_out = train_chunks[split_at:]

    os.makedirs("data/processed", exist_ok=True)
    with open("data/processed/train.json", "w") as f:
        json.dump(train_out, f)
    with open("data/processed/val.json", "w") as f:
        json.dump(val_out, f)

    print(f"\nDone. Train chunks: {len(train_out)}, Val chunks: {len(val_out)}")
    print("Saved to data/processed/train.json and val.json")


if __name__ == "__main__":
    main()