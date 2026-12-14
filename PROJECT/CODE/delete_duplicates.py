import glob, hashlib, json, os
import numpy as np
import torch
from PIL import Image

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dedup_cache.json")


def _load(path, size=48):
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)


def _unit(batch):
    a = torch.tensor(np.stack(batch)).flatten(1)
    a = a - a.mean(1, keepdim=True)
    return a / (a.norm(dim=1, keepdim=True) + 1e-8)


# original, mirrored left to right, upside down, rotated 180 degrees
FLIPS = [lambda a: a, lambda a: a[:, ::-1], lambda a: a[::-1], lambda a: a[::-1, ::-1]]


def _best_match(query_imgs, ref):
    """Similarity of every query image with every reference image, taking the best of the four orientations."""
    best = None
    for f in FLIPS:
        s = _unit([f(x).copy() for x in query_imgs]) @ ref.T
        best = s if best is None else torch.maximum(best, s)
    return best


def keep_train_indices(train_paths, test_paths, thr=0.99):
    """Indices of training images to keep.

    Drops (a) training images with a near copy in the test set and (b) later copies of an image that already
    appears earlier in the training set. A near copy is a correlation of 48x48 grayscale versions >= thr,
    in any of four orientations (original, mirrored, upside down, rotated 180).
    The test set is left untouched. Result is cached in dedup_cache.json.
    """
    key = hashlib.md5(("flips|" + "|".join(train_paths) + "#" + "|".join(test_paths) + f"#{thr}").encode()).hexdigest()
    if os.path.exists(CACHE):
        c = json.load(open(CACHE))
        if c.get("key") == key:
            return c["keep"]
    tr_imgs = [_load(p) for p in train_paths]
    te_imgs = [_load(p) for p in test_paths]
    tr = _unit(tr_imgs)
    drop_test = _best_match(te_imgs, tr).max(0).values >= thr
    drop_dup = torch.tril(_best_match(tr_imgs, tr), diagonal=-1).max(1).values >= thr
    keep = [i for i in range(len(train_paths)) if not (drop_test[i] or drop_dup[i])]
    json.dump(dict(key=key, keep=keep, n_train=len(train_paths), drop_test=int(drop_test.sum()),
                   drop_dup=int(drop_dup.sum()), kept=len(keep)), open(CACHE, "w"))
    print(f"dedup: kept {len(keep)} of {len(train_paths)} training images "
          f"({int(drop_test.sum())} copies of test images, {int(drop_dup.sum())} repeated within train)")
    return keep
