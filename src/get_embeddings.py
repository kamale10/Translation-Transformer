import numpy as np
import h5py

embeddings = {}
words = []

with open("cc.en.300.vec", "r", encoding="utf-8", newline="\n", errors="ignore") as f:
    first_line = f.readline().strip()
    vocab_size, dim = map(int, first_line.split())

    matrix = np.zeros((vocab_size, dim), dtype=np.float32)

    for i, line in enumerate(f):
        tokens = line.rstrip().split(" ")
        word = tokens[0]
        vec = np.array(tokens[1:], dtype=np.float32)
        words.append(word)
        matrix[i] = vec

# Save with proper string dtype
with h5py.File("english_embed.h5", "w") as f:
    string_dt = h5py.string_dtype(encoding="utf-8")
    f.create_dataset("embeddings", data=matrix)
    f.create_dataset("words", data=np.array(words, dtype=string_dt))  # ✅ UTF-8 safe
