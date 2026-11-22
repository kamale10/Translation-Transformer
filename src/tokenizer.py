import json
import numpy as np
import h5py

with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# vocab
ar_set, en_set = set(), set()
for ar_sent, en_sent in data:
    ar_set.update(ar_sent)
    en_set.update(en_sent)

ar_lst = list(ar_set)
en_lst = list(en_set)

# mappings
ar2idx = {w: i for i, w in enumerate(ar_lst)}
en2idx = {w: i for i, w in enumerate(en_lst)}

# embeddings
ar_embed = np.random.uniform(-0.05, 0.05, (len(ar_lst), 128)).astype(np.float32)
en_embed = np.random.uniform(-0.05, 0.05, (len(en_lst), 128)).astype(np.float32)

# store tokenized sequences as INT arrays (much smaller)
max_len = 120
ar_tokenized = []
en_tokenized = []

for ar_sent, en_sent in data:
    ar_idx = [ar2idx[w] for w in ar_sent[:max_len]]
    en_idx = [en2idx[w] for w in en_sent[:max_len]]

    ar_tokenized.append(ar_idx)
    en_tokenized.append(en_idx)

ar_tokenized = np.array(ar_tokenized, dtype=np.int32)
en_tokenized = np.array(en_tokenized, dtype=np.int32)

# save
with h5py.File("data.h5", "w") as f:
    f.create_dataset("ar_embed", data=ar_embed)
    f.create_dataset("en_embed", data=en_embed)
    f.create_dataset("ar_tokenized", data=ar_tokenized)
    f.create_dataset("en_tokenized", data=en_tokenized)

with open("meta.json", "w", encoding="utf-8") as f:
    json.dump({"ar_lst": ar_lst, "en_lst": en_lst}, f, ensure_ascii=False, indent=2)
