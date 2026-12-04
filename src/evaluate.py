import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import h5py
import numpy as np
from sacrebleu.metrics import BLEU

import baseline
import tokenizer
import transformer


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_split(split, args, checkpoint, model, meta):
    rows = list(baseline.parallel(args.data_dir / f'{split}.en', args.data_dir / f'{split}.es'))
    if not rows or any(not source or not target for _, source, target in rows):
        raise ValueError('Evaluation requires nonempty aligned pairs')
    source_hashes, target_hashes = set(model['source_hashes']), set(model['target_hashes'])
    overlap = sum(baseline.fingerprint(source) in source_hashes or baseline.fingerprint(target) in target_hashes
                  for _, source, target in rows)
    if overlap:
        raise ValueError(f'{split}: {overlap} rows overlap baseline training data')
    weights = checkpoint['weights']
    embed_len, num_heads, _, _ = checkpoint['config']
    en_lst, es_lst = checkpoint['vocabularies']
    en_map = {token: index for index, token in enumerate(en_lst)}
    es_map = {token: index for index, token in enumerate(es_lst)}
    references = [' '.join(target) for _, _, target in rows]
    sources = [' '.join(source) for _, source, _ in rows]
    start = time.perf_counter()
    baseline_predictions = [' '.join(baseline.translate(source, model['lexicon'])) for _, source, _ in rows]
    baseline_seconds = tyoure notime.perf_counter() - start
    predictions = []
    total_loss, total_tokens, source_unknown, target_unknown, capped = 0.0, 0, 0, 0, 0
    start = time.perf_counter()
    records_path = args.output_dir / f'{split}_translations.jsonl'
    with records_path.open('w', encoding='utf-8') as records:
        for index, (line, source, target) in enumerate(rows, 1):
            if max(len(source), len(target)) + 2 > meta['max_len']:
                raise ValueError(f'{split} line {line}: exceeds stored sequence limit; refusing silent truncation')
            source_ids, source_length = tokenizer.encode(source, en_map, meta['max_len'])
            target_ids, target_length = tokenizer.encode(target, es_map, meta['max_len'])
            x = np.asarray(source_ids[:source_length], dtype=np.int32)
            y = np.asarray(target_ids[:target_length], dtype=np.int32)
            source_unknown += int(np.sum(x == en_map['UNK']))
            target_unknown += int(np.sum(y == es_map['UNK']))
            decoded = transformer.greedy_decode(x, weights, num_heads, es_map['START'], es_map['STOP'],
                                                es_map['PAD'], args.max_tokens)
            capped += int(decoded[-1] != es_map['STOP'])
            special = {es_map['START'], es_map['STOP'], es_map['PAD']}
            prediction = ' '.join(es_lst[int(token)] for token in decoded if int(token) not in special)
            predictions.append(prediction)
            output = transformer.transformer_forward(x, y[:-1], embed_len, len(y) - 1, num_heads, weights)
            ground = transformer.make_ground(y[1:], len(es_lst))
            total_loss += transformer.cross_entropy_loss(output['output'], ground) * len(ground)
            total_tokens += len(ground)
            records.write(json.dumps({'line': line, 'source': sources[index - 1],
                                      'reference': references[index - 1], 'baseline': baseline_predictions[index - 1],
                                      'transformer': prediction}, ensure_ascii=False) + '\n')
            if index % 100 == 0:
                records.flush()
                print(f'{split}: {index}/{len(rows)} pairs evaluated', flush=True)
    seconds = time.perf_counter() - start
    metric = BLEU(tokenize='none', lowercase=False, smooth_method='exp', effective_order=False, force=True)
    baseline_score = metric.corpus_score(baseline_predictions, [references]).score
    transformer_score = metric.corpus_score(predictions, [references]).score
    result = {
        'split': split, 'pairs': len(rows), 'training_overlap_pairs': overlap,
        'preprocessing': 'NFC_lower_unicode_words_punctuation_v1',
        'reference_policy': 'Original normalized Spanish text; no UNK replacement or truncation',
        'bleu_signature': str(metric.get_signature()),
        'baseline': {'bleu': baseline_score, 'decoding_seconds': baseline_seconds},
        'transformer': {'bleu': transformer_score, 'token_cross_entropy': total_loss / total_tokens,
                        'cross_entropy_policy': 'Teacher-forced vocabulary-mapped targets including STOP; OOV maps to UNK',
                        'source_unknown_tokens': source_unknown, 'target_unknown_tokens': target_unknown,
                        'generation_limit_reached': capped, 'max_generated_tokens': args.max_tokens,
                        'evaluation_seconds': seconds},
    }
    for name, lines in [('sources', sources), ('references', references),
                        ('baseline_predictions', baseline_predictions), ('transformer_predictions', predictions)]:
        (args.output_dir / f'{split}_{name}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    baseline.write_json(args.output_dir / f'{split}_metrics.json', result)
    print(f'{split}: baseline BLEU={baseline_score:.4f}, Transformer BLEU={transformer_score:.4f}', flush=True)
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=root / 'src/transformer_50k.pkl')
    parser.add_argument('--baseline', type=Path, default=root / 'output/baseline_model.json')
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--meta', type=Path, default=root / 'src/meta.json')
    parser.add_argument('--tokenized-data', type=Path, default=root / 'src/data.h5')
    parser.add_argument('--output-dir', type=Path, default=root / 'output/final_evaluation')
    parser.add_argument('--splits', nargs='+', choices=['dev', 'test'], default=['dev', 'test'])
    parser.add_argument('--max-tokens', type=int, default=31)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error('--max-tokens must be positive')
    with args.checkpoint.open('rb') as handle:
        checkpoint = pickle.load(handle)
    model = json.loads(args.baseline.read_text(encoding='utf-8'))
    meta = json.loads(args.meta.read_text(encoding='utf-8'))
    if checkpoint['vocabularies'] != (meta['en_lst'], meta['es_lst']):
        raise ValueError('Checkpoint and metadata vocabularies differ')
    with h5py.File(args.tokenized_data, 'r') as handle:
        np.testing.assert_array_equal(handle['train/line_numbers'][:], model['training']['selected_line_numbers'])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256(args.checkpoint),
                'baseline': str(args.baseline), 'baseline_sha256': sha256(args.baseline),
                'completed_epochs': checkpoint['completed_epochs'], 'next_step': checkpoint['next_step'],
                'model_config': checkpoint['config'], 'training_pairs': model['training']['selected_pairs'],
                'max_generated_tokens': args.max_tokens, 'files': {}}
    for split in args.splits:
        for lang in ['en', 'es']:
            path = args.data_dir / f'{split}.{lang}'
            manifest['files'][str(path)] = sha256(path)
    baseline.write_json(args.output_dir / 'run_manifest.json', manifest)
    results = {split: evaluate_split(split, args, checkpoint, model, meta) for split in args.splits}
    baseline.write_json(args.output_dir / 'summary.json', results)


if __name__ == '__main__':
    main()
