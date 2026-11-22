import h5py

# open file (read-only)
with h5py.File("data.h5", "r") as f:
    # list all datasets/groups
    print("Keys:", list(f.keys()))

    # access one dataset
    ar_tokenized = f["ar_tokenized"][:5]   # load first 5 samples
    print(ar_tokenized.shape)
    print(ar_tokenized)
