# English–Spanish Translation with a NumPy Transformer

This project trains a small encoder–decoder Transformer from scratch on 50,000 English–Spanish sentence pairs from OPUS-100. It uses NumPy with manually computed gradients and an Adam optimizer. A raw sentence-co-occurrence translator provides a simple baseline.

**Run all commands below from the repository root, not from `src`.**

## Files

| File | Purpose |
|---|---|
| `baseline.py` | Select training pairs, fit the lexical baseline, and evaluate it. |
| `tokenizer.py` | Build training-only vocabularies and encode the parallel splits. |
| `transformer.py` | Train, save/resume checkpoints, and perform greedy decoding. |
| `evaluate.py` | Evaluate saved models against identical original references without training. |
| `make_figures.py` | Generate figures and selected translation examples from saved results. |

`make_data.py`, `open_embed.py`, and `r.py` are older utilities and are not required for this workflow.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p output
```

For figure generation, also install:

```bash
.venv/bin/python -m pip install -r requirements-figures.txt
```

The implementation runs on CPU, processes one sentence pair per update, and does not require a GPU. `OPENBLAS_NUM_THREADS=1` sets the BLAS thread count for the commands below.

## Dataset

Use the English–Spanish OPUS-100 v1.0 release. The original split contains 1,000,000 training pairs, 2,000 development pairs, and 2,000 test pairs. Dataset source: [OPUS-100 archive](https://object.pouta.csc.fi/OPUS-100/v1.0/opus-100-corpus-en-es-v1.0.tar.gz). See [Zhang et al. (2020)](https://aclanthology.org/2020.acl-main.148/) for the dataset paper.

Place the aligned UTF-8 files, or symlinks to them, at:

```text
data/train.en    data/train.es
data/dev.en      data/dev.es
data/test.en     data/test.es
```

Each line is one sentence, aligned with the same line in the other language. The archive names these files `opus.en-es-train.en`, `opus.en-es-train.es`, and similarly for `dev` and `test`.

### Select 50,000 pairs and train the baseline

```bash
.venv/bin/python src/baseline.py train \
  --source data/train.en --target data/train.es \
  --exclude-source data/dev.en --exclude-target data/dev.es \
  --exclude-source data/test.en --exclude-target data/test.es \
  --seed 42 --limit 50000 --max-tokens 30 \
  --model output/baseline_model.json
```

The selector removes empty pairs, sentences exceeding 30 tokens on either side, duplicate pairs, and normalized source or target matches with held-out data. It samples 50,000 pairs from the remaining eligible data and saves their original line numbers in the baseline model. Held-out data is used for overlap exclusion, not for fitting vocabulary or translation counts.

The baseline maps each English word to the Spanish token with the highest sentence-co-occurrence count, retaining source order and copying unseen source words. It is **not an alignment model or a reliable bilingual dictionary**: frequent punctuation dominates many entries.

### Tokenize the same training pairs

```bash
.venv/bin/python src/tokenizer.py \
  --train-manifest output/baseline_model.json \
  --max-len 244
```

Keep `--train-manifest` to reproduce the 50,000-pair experiment. Omitting it fits vocabularies and encodes all available training pairs instead.

Preprocessing applies Unicode NFC normalization, lowercasing, and separate punctuation tokens. Vocabularies are built only from the selected training pairs, with IDs `PAD=0`, `START=1`, `STOP=2`, and `UNK=3`. The recorded experiment has 28,517 English and 38,437 Spanish vocabulary entries, including these special tokens.

Outputs:

- `src/meta.json`: vocabularies, token mappings, preprocessing information, and split statistics.
- `src/data.h5`: `train`, `dev`, and `test` groups containing token arrays, lengths, and original line numbers.

The storage width is 244 tokens, but training removes trailing padding per sentence. Selected training sequences have at most 32 tokens including START and STOP. The recorded evaluation data is not truncated at this width. Rebuilding these files can change token IDs; keep the matching metadata and checkpoint together.

## Train the Transformer

The recorded model has one encoder block, one decoder block, embedding width 128, eight attention heads, and feed-forward width 512. It uses sinusoidal positions, causal decoder masking, cross-attention, residual connections, and layer normalization. Attention heads are concatenated without an additional output projection. There is no dropout, learning-rate schedule, or pretrained embedding model.

Training uses shifted next-token targets with teacher forcing and manual backpropagation. Adam uses `beta1=0.9`, `beta2=0.999`, and `epsilon=1e-8`. The recorded run trained on the same 50,000 pairs for five epochs: 250,000 updates, not 250,000 distinct pairs.

```bash
set -o pipefail
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u src/transformer.py \
  --examples 50000 \
  --epochs 5 \
  --learning-rate 0.0001 \
  --eval-examples 2000 \
  --checkpoint src/transformer_50k.pkl \
  2>&1 | tee output/transformer_50k.log
```

This starts a fresh model and writes to the specified checkpoint and log paths. Choose different paths to preserve an existing run. The log prints an update after each epoch, so there can be a long interval without terminal output.

| Argument | Meaning |
|---|---|
| `--examples` | Number of training pairs; `0` means all rows in the training group. Current default: `0`. |
| `--epochs` | Number of epochs to run in this invocation. Current default: `50`; specify it explicitly. |
| `--learning-rate` | Adam learning rate. Current default: `0.0001`. |
| `--eval-examples` | Evaluation sample size per split after training; does not change training size. Default: `10`. |
| `--checkpoint` | Checkpoint destination. Default: `src/checkpoint.pkl`. |
| `--resume` | Restore weights, optimizer moments, and update counter from that checkpoint. |

Checkpoints are saved after each completed epoch, before the final evaluation. An interrupted partial epoch is not saved. Each checkpoint includes weights, optimizer state, vocabulary order, model dimensions, and completed-epoch count. Only load trusted checkpoint files: the format uses Python pickle.

To continue a saved model for **one additional epoch**:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u src/transformer.py \
  --examples 50000 --epochs 1 --learning-rate 0.0001 \
  --eval-examples 2000 --checkpoint src/transformer_50k.pkl --resume
```

Training's built-in evaluation scores training and development samples, not the test split. It uses vocabulary-mapped references. Use the separate script below for reportable comparisons with original references.

## Evaluate saved models without retraining

With `src/transformer_50k.pkl`, `output/baseline_model.json`, and matching `src/meta.json` / `src/data.h5` available:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u src/evaluate.py
```

By default, this evaluates all 2,000 development pairs and all 2,000 test pairs. To evaluate only development data during model selection:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -u src/evaluate.py \
  --splits dev --output-dir output/dev_evaluation
```

The script checks vocabulary consistency, selected training line IDs, and held-out overlap. Both systems are scored against identical original Spanish references, normalized and tokenized without replacing reference words with UNK. Transformer decoding is greedy, with a limit of 31 generated tokens including a possible STOP token. No weights are updated.

Results are written to `output/final_evaluation/` by default:

- `summary.json`: combined development and test results.
- `{dev,test}_metrics.json`: BLEU, neural token loss, unknown-token counts, and decoding-limit counts.
- `{dev,test}_translations.jsonl`: every source, reference, and both predictions, with original line IDs.
- `{dev,test}_{sources,references,baseline_predictions,transformer_predictions}.txt`: aligned text files.
- `run_manifest.json`: checkpoint and data hashes, model dimensions, and training-step metadata.

BLEU uses SacreBLEU 2.6.0 for the recorded results, exponential smoothing, and `tokenize=none` on pretokenized text. These are normalized corpus BLEU scores, not percentage accuracy or directly comparable to scores using different preprocessing. Neural token loss includes STOP and uses vocabulary-mapped targets; the deterministic baseline has no comparable cross-entropy.

### Recorded results

| Model | Development BLEU | Test BLEU |
|---|---:|---:|
| Raw sentence-co-occurrence baseline | 3.1076 | 2.3844 |
| NumPy Transformer, 50,000 pairs, five epochs | 3.9973 | 3.7076 |

Transformer development/test token losses are 6.1140/6.1428. The model improves over a weak baseline but still makes substantial meaning, repetition, and copying errors. No multiple-seed study or significance test was performed. Re-running with different software versions or numerical libraries may change results; the saved manifest identifies the checkpoint actually evaluated.

## Generate report figures

After completing the default development and test evaluation:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python src/make_figures.py
```

Figures are written to `output/figures/` as PNG, PDF, and SVG. The script also saves figure data, captions, and selected test examples as JSON and CSV. The selected examples are illustrations, not a random or representative sample.

This figure script is specific to the recorded experiment: it expects a five-epoch log at `output/transformer_50k.log`, evaluation files in `output/final_evaluation/`, and 2,000 test predictions. It does not retrain either model.

## Tests

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

Tests cover preprocessing, baseline behavior, target shifting, trimming, loss-gradient consistency, checkpoint resumption, and decoding boundaries. They do not establish translation quality.

## Artifacts and AI assistance

Datasets, HDF5 arrays, vocabulary metadata, and the baseline model are excluded by the current Git ignore rules; a fresh clone may not contain them. A saved Transformer checkpoint must also be supplied or trained before evaluation. This README documents the local implementation and does not imply that every artifact has been uploaded to GitHub.

The student supplied the initial prototype and directed the project. Codex assistance included baseline and tokenizer implementation, Transformer debugging and changes, evaluation code and execution, figures, report drafting, and this README. AI-assisted work should not be presented as independently authored student code or writing. The final authorship and AI-use statements should describe the actual contributions and follow the course requirements.
