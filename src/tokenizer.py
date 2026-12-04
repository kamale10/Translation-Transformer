import argparse
import json
import re
import unicodedata
from itertools import zip_longest
from pathlib import Path

import h5py
import numpy as np

SPECIAL_TOKENS = ['PAD', 'START', 'STOP', 'UNK']


def tokenize(text):
    return re.findall(r'\w+|[^\w\s]', unicodedata.normalize('NFC', text).lower())


def read_pairs(data_dir, split, selected=None):
    with (data_dir / f'{split}.en').open(encoding='utf-8') as en_file, \
            (data_dir / f'{split}.es').open(encoding='utf-8') as es_file:
        for line, (en, es) in enumerate(zip_longest(en_file, es_file), 1):
            if en is None or es is None:
                raise ValueError(f'{split}: English and Spanish line counts differ at line {line}')
            if selected is None or line in selected:
                yield line, tokenize(en), tokenize(es)


def encode(tokens, mapping, max_len):
    ids = [mapping['START']]
    ids.extend(mapping.get(token, mapping['UNK']) for token in tokens[:max_len - 2])
    ids.append(mapping['STOP'])
    length = len(ids)
    ids.extend([mapping['PAD']] * (max_len - length))
    return ids, length


def prepare(data_dir, output_dir, max_len=120, train_manifest=None):
    if max_len < 3:
        raise ValueError('max_len must be at least 3, including START and STOP')
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    selected = None
    if train_manifest:
        manifest = json.loads(Path(train_manifest).read_text(encoding='utf-8'))
        selected = set(manifest['training']['selected_line_numbers'])
        if not selected or any(not isinstance(i, int) or i < 1 for i in selected):
            raise ValueError('Training manifest must contain positive line numbers')
    en_vocab, es_vocab = set(), set()
    train_count = 0
    for _, en, es in read_pairs(data_dir, 'train', selected):
        en_vocab.update(en)
        es_vocab.update(es)
        train_count += 1
    if not train_count or (selected is not None and train_count != len(selected)):
        raise ValueError('Training data is empty or manifest line numbers are missing')
    en_lst = SPECIAL_TOKENS + sorted(en_vocab)
    es_lst = SPECIAL_TOKENS + sorted(es_vocab)
    en2idx = {word: i for i, word in enumerate(en_lst)}
    es2idx = {word: i for i, word in enumerate(es_lst)}
    splits = ['train', 'test']
    if (data_dir / 'dev.en').exists() or (data_dir / 'dev.es').exists():
        splits.insert(1, 'dev')
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {'en_lst': en_lst, 'es_lst': es_lst, 'en2idx': en2idx, 'es2idx': es2idx,
                'special_tokens': {word: i for i, word in enumerate(SPECIAL_TOKENS)},
                'max_len': max_len, 'normalization': 'NFC_lower_unicode_words_punctuation',
                'train_manifest': str(train_manifest) if train_manifest else None,
                'data_dir': str(data_dir.resolve()), 'splits': {}}
    with h5py.File(output_dir / 'data.h5', 'w') as handle:
        for split in splits:
            group = handle.create_group(split)
            datasets = {lang: group.create_dataset(f'{lang}_tokenized', (0, max_len),
                        maxshape=(None, max_len), dtype='i4', chunks=(256, max_len),
                        compression='gzip') for lang in ('en', 'es')}
            lengths = {lang: group.create_dataset(f'{lang}_lengths', (0,), maxshape=(None,),
                       dtype='i4', compression='gzip') for lang in ('en', 'es')}
            line_ids = group.create_dataset('line_numbers', (0,), maxshape=(None,), dtype='i8')
            stats = {'pairs': 0, 'en_truncated': 0, 'es_truncated': 0,
                     'en_unknown': 0, 'es_unknown': 0}
            batch = []

            def flush():
                start, stop = datasets['en'].shape[0], datasets['en'].shape[0] + len(batch)
                for lang, index in [('en', 1), ('es', 2)]:
                    datasets[lang].resize((stop, max_len))
                    datasets[lang][start:stop] = [row[index][0] for row in batch]
                    lengths[lang].resize((stop,))
                    lengths[lang][start:stop] = [row[index][1] for row in batch]
                line_ids.resize((stop,))
                line_ids[start:stop] = [row[0] for row in batch]
                batch.clear()

            for line, en, es in read_pairs(data_dir, split, selected if split == 'train' else None):
                encoded = []
                for lang, tokens, mapping in [('en', en, en2idx), ('es', es, es2idx)]:
                    ids, length = encode(tokens, mapping, max_len)
                    encoded.append((ids, length))
                    stats[f'{lang}_truncated'] += int(len(tokens) > max_len - 2)
                    stats[f'{lang}_unknown'] += ids.count(mapping['UNK'])
                batch.append((line, *encoded))
                stats['pairs'] += 1
                if len(batch) == 256:
                    flush()
            if batch:
                flush()
            metadata['splits'][split] = stats
            print(split, json.dumps(stats))
        handle['en_tokenized'] = handle['train/en_tokenized']
        handle['es_tokenized'] = handle['train/es_tokenized']
    (output_dir / 'meta.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
                                          encoding='utf-8')
    print(f'Vocabulary sizes: English={len(en_lst)}, Spanish={len(es_lst)}')
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--max-len', type=int, default=120)
    parser.add_argument('--train-manifest', type=Path)
    args = parser.parse_args()
    prepare(args.data_dir, args.output_dir, args.max_len, args.train_manifest)


if __name__ == '__main__':
    main()
