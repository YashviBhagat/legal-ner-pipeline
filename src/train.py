"""
Fine-tune LegalBERT for token classification (NER) on our BIO-tagged CUAD data.

Designed to run on Google Colab with a GPU, but works anywhere.
Expects data/processed/train.json and val.json to exist.

Run:
    python src/train.py
"""

import json
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
import evaluate

import config


def load_json_as_dataset(path):
    """Load our preprocessed JSON and turn it into a HuggingFace Dataset.
    (This is the 'convert JSON -> HF dataset at train time' plan from Phase 2.)
    """
    with open(path) as f:
        data = json.load(f)
    return Dataset.from_list(data)


def main():
    # --- Load data ---
    print("Loading processed data...")
    train_ds = load_json_as_dataset("data/processed/train.json")
    val_ds = load_json_as_dataset("data/processed/val.json")
    print(f"Train: {len(train_ds)} chunks | Val: {len(val_ds)} chunks")

    # --- Load tokenizer + model ---
    print("Loading LegalBERT...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,   # so the saved model knows label names
        label2id=config.LABEL2ID,
    )

    # --- Metric: seqeval (entity-level F1, not token accuracy) ---
    seqeval = evaluate.load("seqeval")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)

        # Remove ignored positions (-100) and convert ids back to label strings
        true_preds, true_labels = [], []
        for pred, lab in zip(predictions, labels):
            seq_pred, seq_lab = [], []
            for p, l in zip(pred, lab):
                if l != -100:
                    seq_pred.append(config.ID2LABEL[p])
                    seq_lab.append(config.ID2LABEL[l])
            true_preds.append(seq_pred)
            true_labels.append(seq_lab)

        results = seqeval.compute(predictions=true_preds, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }

    # --- Data collator: pads batches dynamically ---
    data_collator = DataCollatorForTokenClassification(tokenizer)

    # --- Training configuration ---
    training_args = TrainingArguments(
        output_dir="./legal-ner-model",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=7,
        warmup_ratio=0.1,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # --- Train ---
    print("Starting training...")
    trainer.train()

    # --- Save the final model + tokenizer ---
    print("Saving model...")
    trainer.save_model("./legal-ner-model")
    tokenizer.save_pretrained("./legal-ner-model")
    print("Done. Model saved to ./legal-ner-model")


if __name__ == "__main__":
    main()