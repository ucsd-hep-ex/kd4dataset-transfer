"""Split JetClass ROOT files into K consecutive pieces each (same tree, every original branch, same jets in order).

    python scripts/split_root.py OUT_DIR K FILE [FILE...]

`HToBB_000.root` becomes `HToBB_000_p00.root` ... `HToBB_000_p<K-1>.root`. weaver sorts the training files and
gives data worker w the files w, w+W, w+2W, ... (W workers), so with one file per class every worker would see
only one or two classes. With K pieces per class (K a multiple of W), every worker gets K/W pieces of every
class. K = 12 serves 1, 2, 3, 4, 6 and 12 workers.

uproot writes a counter branch `n<name>` next to every jagged branch, so the pieces have those extra
branches; weaver reads only the branches its data config names, and every original branch is unchanged.
"""
import os
import sys

import awkward as ak
import numpy as np
import uproot


def _write(dst, arrays):
    data = {k: arrays[k] for k in arrays.fields}
    with uproot.recreate(dst) as f:
        f.mktree('tree', {k: (ak.type(v).content if v.ndim > 1 else ak.to_numpy(v).dtype) for k, v in data.items()})
        f['tree'].extend({k: (v if v.ndim > 1 else ak.to_numpy(v)) for k, v in data.items()})


def split(src, out_dir, k):
    """Write the K pieces of `src`; returns their paths. Piece sizes differ by at most one jet."""
    with uproot.open(src) as f:
        arrays = f['tree'].arrays()
    n = len(arrays)
    edges = np.linspace(0, n, k + 1).round().astype(int)
    stem = os.path.splitext(os.path.basename(src))[0]
    paths = []
    for i in range(k):
        dst = os.path.join(out_dir, '%s_p%02d.root' % (stem, i))
        _write(dst, arrays[edges[i]:edges[i + 1]])
        paths.append(dst)
    return paths


if __name__ == '__main__':
    out, k = sys.argv[1], int(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    for src in sys.argv[3:]:
        for p in split(src, out, k):
            print(p)
