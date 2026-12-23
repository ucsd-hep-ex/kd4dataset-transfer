"""Copy the first N jets of JetClass ROOT files into small files (same tree, same branches).

    uv run python scripts/trim_root.py OUT_DIR N FILE [FILE...]

Used to build CPU-sized subsets of real data for checks; never for results that go in a paper.
"""
import os
import sys

import awkward as ak
import uproot


def trim(src, dst, n):
    with uproot.open(src) as f:
        arrays = f['tree'].arrays(entry_stop=n)
    data = {k: arrays[k] for k in arrays.fields}
    with uproot.recreate(dst) as f:
        f.mktree('tree', {k: (ak.type(v).content if v.ndim > 1 else ak.to_numpy(v).dtype) for k, v in data.items()})
        f['tree'].extend({k: (v if v.ndim > 1 else ak.to_numpy(v)) for k, v in data.items()})


if __name__ == '__main__':
    out, n = sys.argv[1], int(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    for src in sys.argv[3:]:
        dst = os.path.join(out, os.path.basename(src))
        trim(src, dst, n)
        print(dst, n)
