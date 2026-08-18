

https://github.com/user-attachments/assets/53e67601-7c1c-400b-b0e3-12cd000c71aa





# Legal NER Pipeline

**Fine-tuning LegalBERT for Named Entity Recognition on legal contracts.** This project extracts key clauses — parties, dates, governing law, anti-assignment, and renewal terms — from commercial legal contracts sourced from SEC EDGAR filings.

It is a complete, end-to-end machine learning pipeline: data engineering, model fine-tuning, evaluation, inference, testing, and containerized API deployment.

---

## The Problem

Reviewing legal contracts is slow and expensive. A single contract can run 50+ pages, and a reviewer has to hunt through all of it to find the handful of clauses that actually matter — who the parties are, what law governs, when it expires, whether assignment is restricted. The CUAD research paper describes this as "finding needles in a haystack."

This project automates that first pass: it reads a raw contract and instantly surfaces the key clauses, so a human can jump straight to what needs attention instead of reading everything. It's a scaled-down version of the contract-intelligence systems used in legal tech.

---

## Entities Extracted

The model detects six high-value clause types:

| Entity | Description |
|---|---|
| `PARTIES` | The companies or people entering the contract |
| `AGREEMENT_DATE` | The date the contract was signed/executed |
| `EXPIRATION_DATE` | When the contract's term ends |
| `GOVERNING_LAW` | Which jurisdiction's laws govern the contract |
| `ANTI_ASSIGNMENT` | Clause restricting transfer of the contract |
| `RENEWAL_TERM` | Terms describing how/whether the contract renews |

---

## Results

The model was fine-tuned for 7 epochs and evaluated with entity-level F1 (via `seqeval`) on a held-out validation set.

| Entity | Precision | Recall | F1 |
|---|---|---|---|
| GOVERNING_LAW | 0.67 | 0.80 | **0.73** |
| AGREEMENT_DATE | 0.61 | 0.79 | **0.69** |
| RENEWAL_TERM | — | — | ~0.50 |
| ANTI_ASSIGNMENT | 0.44 | 0.47 | 0.45 |
| PARTIES | 0.41 | 0.48 | 0.44 |
| EXPIRATION_DATE | 0.35 | 0.55 | 0.43 |
| **Overall (micro avg)** | **0.49** | **0.66** | **0.56** |

**A note on the score:** CUAD is a genuinely difficult benchmark — even the dataset's authors reported that transformer models showed only "nascent performance" on it. Clause-level extraction with exact-span matching is much harder than typical NER (like tagging person or place names), because entities are often whole sentences and `seqeval` only counts an entity correct if every token boundary matches exactly. An overall F1 of 0.56 with strong performance on the high-signal entities (governing law, dates) is a solid, honest result for this task at this scale.

### A data-driven design decision

The project originally targeted 10 entities. Per-class analysis revealed that several entities had too few training examples to learn reliably — the rarest had only 3 validation examples and scored 0.00 F1. Rather than report noise, the project was refocused on the six entities with sufficient signal, which raised overall F1 from 0.42 to 0.56 while ensuring every reported entity performs meaningfully. This kind of analysis — diagnosing per-class performance and acting on it — is a core part of applied ML work.

---

## How It Works

The pipeline has four main stages:

**1. Data engineering (the hardest part).** The CUAD dataset stores annotations in a question-answering format (question + context + character-position answer spans), not a token-classification format. The core engineering challenge is converting these QA spans into BIO-tagged tokens (`B-PARTIES`, `I-PARTIES`, `O`, etc.) for NER. This is done by:
- Grouping CUAD's ~41 question-rows per contract into a single labeled document
- Using the tokenizer's **offset mapping** to align character-position answer spans onto subword tokens
- Handling long contracts (often 50,000+ characters) with **overlapping chunked tokenization** — sliding a 512-token window with a 128-token stride so entities near chunk boundaries aren't split

**2. Fine-tuning.** Pre-trained LegalBERT (`nlpaueb/legal-bert-base-uncased`) is fine-tuned for token classification using the HuggingFace `Trainer`, with entity-level F1 (`seqeval`) as the evaluation metric and best-checkpoint selection.

**3. Inference.** A standalone `predict.py` module takes raw contract text and returns structured entities. It reuses the same chunking and offset logic, then decodes the model's per-token predictions back into grouped entity strings.

**4. Serving.** The inference module is wrapped in a FastAPI REST API and containerized with Docker, so it can be served as a real HTTP endpoint in any environment.

---

## Tech Stack

- **Python, PyTorch, HuggingFace Transformers**
- **LegalBERT** (`nlpaueb/legal-bert-base-uncased`)
- **CUAD Dataset** (510 commercial legal contracts from SEC EDGAR)
- **seqeval** for entity-level evaluation
- **FastAPI + Uvicorn** for the REST API
- **Docker** for containerization
- **pytest** for testing

---

## Project Structure

```
legal-ner-pipeline/
├── src/
│   ├── config.py          # Single source of truth: entities, label mappings, model name
│   ├── preprocess.py      # CUAD QA format -> BIO tokens (chunking + offset alignment)
│   ├── train.py           # Fine-tuning script (HuggingFace Trainer)
│   └── predict.py         # Inference: raw text -> structured entities
├── app/
│   ├── main.py            # FastAPI REST API wrapping predict.py
│   └── static/
│       └── index.html     # Simple web UI for the demo
├── tests/
│   └── test_predict.py    # Unit tests for the inference pipeline
├── notebooks/
│   └── 01_data_exploration.ipynb
├── Dockerfile             # Containerizes the FastAPI service
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Setup

```bash
# Clone the repo
git clone https://github.com/YashviBhagat/legal-ner-pipeline.git
cd legal-ner-pipeline

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Preprocess the data

Downloads CUAD and converts it into BIO-tagged, chunked training data:

```bash
cd src
python preprocess.py
cd ..
```

This produces `data/processed/train.json` and `data/processed/val.json`.

### 3. Train the model

Fine-tunes LegalBERT. A GPU is strongly recommended (training was done on a free Google Colab T4). Training takes roughly 15–25 minutes on a T4:

```bash
PYTHONPATH=src python src/train.py
```

The trained model is saved to `./legal-ner-model`.

### 4. Run inference from the command line

```bash
PYTHONPATH=src python src/predict.py "This Agreement is made between Acme Corp. and Beta LLC, governed by the laws of Delaware, dated March 15, 2021."
```

### 5. Run the API locally

```bash
PYTHONPATH=src uvicorn app.main:app --reload --port 8000
```

Then open `http://localhost:8000/docs` for the interactive API documentation, or `http://localhost:8000/` for the web UI.

### 6. Run with Docker

```bash
# Build the container
docker build -t legal-ner .

# Run it (serves on port 7860)
docker run -p 7860:7860 legal-ner
```

Then open `http://localhost:7860/` for the web UI or `http://localhost:7860/docs` for the API.

### 7. Run the tests

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

---

## API Usage

**Endpoint:** `POST /predict`

**Request:**
```json
{
  "text": "THIS DISTRIBUTOR AGREEMENT is made between Electric City Corp. and Electric City of Illinois LLC, this 7th day of September, 1999. This Agreement shall be governed by the laws of the State of Illinois."
}
```

**Response:**
```json
{
  "entities": {
    "PARTIES": ["Electric City Corp.", "Electric City of Illinois LLC"],
    "AGREEMENT_DATE": ["7th day of September, 1999"],
    "GOVERNING_LAW": ["the laws of the State of Illinois"]
  }
}
```

---

## Key Engineering Decisions

- **Offset-based span alignment.** Character-position answer spans are mapped onto subword tokens using the tokenizer's offset mapping, which handles subword splitting (e.g. "Acme" → `acm` + `##e`) automatically without any special-case code.

- **Overlapping chunked tokenization.** Contracts far exceed BERT's 512-token limit. A sliding window with stride overlap preserves entities that fall near chunk boundaries, so nothing is lost when a clause straddles two windows.

- **Model as a swappable artifact.** The serving layer loads the model from a configurable path and contains no training logic, so an improved model can be deployed without changing any serving code — the model-registry pattern used in production ML systems.

- **Testing the pipeline, not the predictions.** Because a fine-tuned model's outputs aren't deterministic enough to assert exact strings, the unit tests verify the function's contract (output structure, valid entity types, edge cases like empty and no-entity input) rather than specific predictions.

---

## Possible Future Enhancements

- Hyperparameter search (e.g. Optuna) to squeeze out additional performance
- Expanding back to more entity types as more training data becomes available
- PDF input support (extract text, then run NER)
- Asynchronous processing for very large documents

---

## Author

**Yashvikumari Bhagat** · [github.com/YashviBhagat](https://github.com/YashviBhagat)

Model published on the Hugging Face Hub: [Yashvii16/legal-ner-model](https://huggingface.co/Yashvii16/legal-ner-model)
