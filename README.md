# Legal NER Pipeline

Fine-tuning LegalBERT for Named Entity Recognition on legal contracts.
Extracts key entities like PARTIES, GOVERNING_LAW, EFFECTIVE_DATE from SEC EDGAR contracts.

## Tech Stack
- Python, PyTorch, HuggingFace Transformers
- LegalBERT (nlpaueb/legal-bert-base-uncased)
- CUAD Dataset (510 legal contracts)
- AWS SageMaker (deployment)
- GitHub Actions (CI/CD)

## Project Status
🚧 In Progress

## Entities Detected
- PARTIES
- GOVERNING_LAW
- EFFECTIVE_DATE
- ANTI_ASSIGNMENT
- and 6 more...

## Author
Yashvikumari Bhagat | github.com/YashviBhagat