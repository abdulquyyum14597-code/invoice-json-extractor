---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
---

# Invoice JSON Extractor (SmolLM2-135M)

Turns messy invoice or receipt text (for example OCR output) into clean JSON with `vendor`, `invoice_number`, `date` (YYYY-MM-DD), `currency` and `total`, ready for bookkeeping.

Data: full fine-tune of SmolLM2-135M-Instruct on 500 synthetic invoices from `make_data.py` (formal invoices, emails, one-line receipts, OCR-style text), evaluated on 50 held-out rows.

Metrics: Valid JSON: JSON_PLACEHOLDER, field exact-match: FIELD_PLACEHOLDER

Serving: Llama architecture, safetensors weights and a chat template, so it works with vLLM (`vllm serve <repo>`) and the OpenAI-compatible chat endpoint.

License: Apache-2.0, same as the base model.
