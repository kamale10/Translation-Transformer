# CS221: NumPy Transformer for Translation

Course project targeting short English-to-Spanish translation using a manually differentiated NumPy encoder-decoder Transformer. The planned dataset is OPUS-100, with a word-co-occurrence baseline.

## Current status

This repository preserves the initial prototype. The current scripts use English/Arabic data and require adaptation to the English/Spanish proposal. No verified BLEU scores or completed baseline are included. Known training issues include resetting model/Adam state per example, previous-token targets, and missing padding masks. The code is not yet a validated translation system.

## Files

- `src/transformer.py`: initial NumPy forward/backward components and training loop.
- `src/make_data.py`, `src/tokenizer.py`: preliminary spreadsheet preprocessing and tokenization.
- `src/get_embeddings.py`, `src/open_embed.py`, `src/r.py`: auxiliary embedding/data inspection scripts; pretrained embeddings are outside the intended from-scratch approach.
- `output/progress_report.tex`: AI-assisted working draft, including limitations, references, and disclosure.

## Setup and prototype workflow

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd src
```

The existing preprocessing expects local `.xlsx` files in `src/data/`, with the last two nonempty columns containing Arabic and English text. With compatible input files, the original workflow is:

```bash
python make_data.py
python tokenizer.py
python transformer.py
```

These commands describe the existing prototype; they have not been validated end to end and do not yet implement the planned OPUS-100 workflow. Training requires the generated `data.h5` and `meta.json`. Datasets, generated vocabulary metadata, downloaded embeddings, and model artifacts are excluded from version control. Dependencies are unpinned until a tested environment is established.

## Next steps

Prepare English-Spanish splits; implement and evaluate the baseline; correct training state, target shifting, and masks; validate gradients and tiny-set overfitting; add greedy decoding and reproducible held-out evaluation.

## AI assistance

Codex organized these files, wrote this README, and drafted/formatted the LaTeX working document. The initial Python files were copied unchanged from the supplied project directory; their earlier authorship is not independently verified. No experiments were run during repository setup. The report includes a disclosure and course-policy note: the AI-written draft is a working aid, not a policy-compliant submission.
