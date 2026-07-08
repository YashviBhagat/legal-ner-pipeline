"""Central configuration for the Legal NER pipeline.
All entity definitions and label mappings live here so every
other module (preprocessing, training, inference) shares one source of truth.
"""

# Model checkpoint we fine-tune
MODEL_NAME = "nlpaueb/legal-bert-base-uncased"

# The 10 entities the model will detect.
# Left side = our entity name (used in BIO tags)
# Right side = the exact CUAD category string it maps to
ENTITY_TO_CUAD = {
    "PARTIES": "Parties",
    "AGREEMENT_DATE": "Agreement Date",
    "EFFECTIVE_DATE": "Effective Date",
    "EXPIRATION_DATE": "Expiration Date",
    "GOVERNING_LAW": "Governing Law",
    "ANTI_ASSIGNMENT": "Anti-Assignment",
    "RENEWAL_TERM": "Renewal Term",
    "NOTICE_PERIOD_TO_TERMINATE_RENEWAL": "Notice Period To Terminate Renewal",
    "NON_COMPETE": "Non-Compete",
    "EXCLUSIVITY": "Exclusivity",
}

# Build the BIO label list: O + B-/I- for each entity
LABELS = ["O"]
for entity in ENTITY_TO_CUAD:
    LABELS.append(f"B-{entity}")
    LABELS.append(f"I-{entity}")

# Mappings the model needs: label <-> integer id
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

NUM_LABELS = len(LABELS)  # should be 21

if __name__ == "__main__":
    # Quick self-check when you run this file directly
    print(f"Number of entities: {len(ENTITY_TO_CUAD)}")
    print(f"Number of BIO labels: {NUM_LABELS}")
    print("Labels:", LABELS)