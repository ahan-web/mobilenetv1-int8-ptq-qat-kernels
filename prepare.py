"""Extract only the six data batches from a verified official archive."""
import hashlib
import pickle
import tarfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "cifar-10-python.tar.gz"
DIGEST = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


def split(labels):
    return train_test_split(np.arange(len(labels), dtype=np.int64),
                            train_size=45000, test_size=5000,
                            stratify=labels, random_state=0)


if __name__ == "__main__":
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("CIFAR-10 archive SHA-256 mismatch")
    out = ROOT / "inputs"
    out.mkdir()
    labels = []
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            raw = archive.extractfile("cifar-10-batches-py/" + name).read()
            (out / name).write_bytes(raw)
            if name != "test_batch":
                labels.extend(pickle.loads(raw, encoding="bytes")[b"labels"])
    train, val = split(labels)
    for name, ids, digest in [
        ("train", train, "25e140b01112b5e5d8cd63e18580f7b98c3e60c39664ada3b9c162df4baf6001"),
        ("validation", val, "d19645858bd4b3379f4bfbd3ff1477e04d831b871b0fd2804f23614748e80dc2"),
    ]:
        path = out / (name + ".npy")
        np.save(path, ids)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    np.save(out / "representative512.npy", np.random.default_rng(0).permutation(train)[:512])
