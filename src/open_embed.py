import h5py
import numpy as np
import json

with h5py.File("arabic_embed.h5", "r") as f:
    print("Datasets:", list(f.keys()))

    embeddings = f["embeddings"][:]   # numpy array (vocab_size, dim)
    words = f["words"][:]

    words = [w.decode("utf-8") for w in words]  # decode from bytes

print("Number of words:", len(words))
print("First few words:", words[30000:30050])
print("Embeddings shape:", embeddings.shape)

embed_dict = {}

for i in range(30000):  # take first 30k words
    embed_dict[words[i]] = embeddings[i].tolist()  # <-- convert ndarray to list

with open("arabic_embed.json", "w", encoding="utf-8") as f:
    json.dump(embed_dict, f, ensure_ascii=False, indent=2)

