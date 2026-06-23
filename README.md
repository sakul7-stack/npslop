# Nepali AI Text Detector

Detect AI-generated Nepali text using a fine-tuned XLM-RoBERTa model.

## Pipeline

1. **Scrape** — `scraping/wikipedia_ne.py` collects ~6,000 human-written Nepali Wikipedia articles from the API
2. **Generate** — `scraping/generate_ai_text.py` / `scraping/regenerate_ai.py` call groq, openmodel, nara APIs to create AI text on the same topics
3. **Clean** — `scraping/clean_ai_jsonl.py` removes bluesminds records, junk (<100 chars), and duplicates
4. **Verify** — `scraping/verify_ai_jsonl.py` reports schema issues, broken records, duplicates, coverage
5. **Train** — `colab/ai_text_detector_nepali.ipynb` fine-tunes XLM-RoBERTa on the dataset in Google Colab

## Results

Fine-tuned `xlm-roberta-base` on 12,005 samples (6,000 human + 6,005 AI). Early stopped at epoch 3.

| Metric     | Test Set |
|------------|----------|
| Accuracy   | **97.22%** |
| Precision  | **99.65%** |
| Recall     | **94.78%** |
| F1 Score   | **97.15%** |

## Dataset

### Human Articles
- **`data/ne_wiki_pre2020.jsonl`** (27 MB) — 6,000 human-written Nepali Wikipedia articles scraped from `ne.wikipedia.org`. Each line is a JSON object with `text`, `title`, `pageid`, `revid`, `rev_timestamp`, `char_len`.
- **`data/seen_pageids.txt`** — tracks which page IDs have been scraped so the scraper is resumable.

### AI-Generated Texts
- **`data/ai_generated.jsonl`** (26 MB, gitignored) — 6,005 AI-generated Nepali texts covering the same topics as the human articles. Generated via groq, openmodel, and nara APIs. Regenerate with `scraping/regenerate_ai.py`.
- **`data/ai_generated.jsonl.bak`** (25 MB) — pre-clean backup before removing bluesminds records and duplicates (6,033 records). On the first run, `scraping/clean_ai_jsonl.py` creates this automatically.

### Preprocessed Splits
- **`data/dataset/`** — train (239), val (51), test (52) JSONL splits with `label` field (0=AI, 1=Human) for direct model training.

### Dataset Structure
```jsonc
// Human article (data/ne_wiki_pre2020.jsonl)
{"source": "ne.wikipedia", "pageid": 102605, "title": "...रेडि फर इट?", "text": "...", "char_len": 4213}

// AI-generated article (data/ai_generated.jsonl)
{"source": "ai_openmodel", "provider": "openmodel", "source_pageid": 809, "source_title": "चन्द्रगुप्त", "text": "...", "char_len": 680}
```

## Colab Notebook

`colab/ai_text_detector_nepali.ipynb` uploads the two `.jsonl` files and fine-tunes XLM-RoBERTa with a T4 GPU (~15–30 min).

## Files

| File | Purpose |
|------|---------|
| `scraping/wikipedia_ne.py` | Scrape Nepali Wikipedia via API |
| `scraping/wikipedia_dump.py` | Alternative: extract from dump |
| `scraping/generate_ai_text.py` | Single-threaded AI text generation |
| `scraping/regenerate_ai.py` | Parallel AI text generation with rate limiting |
| `scraping/clean_ai_jsonl.py` | Remove bluesminds, junk, duplicates |
| `scraping/verify_ai_jsonl.py` | Coverage and quality checks |
| `scraping/api_keys.py` | API keys (gitignored) |
| `colab/ai_text_detector_nepali.ipynb` | Colab training notebook |

## Setup

```bash
pip install requests beautifulsoup4
```

For AI generation, create `scraping/api_keys.py` (see `scraping/api_keys.py` for format).
