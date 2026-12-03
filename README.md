# TM-short-align

Standalone TM-score, TM-short, and short-chain alignment package. Its public
API follows the same structure as `nRMSD-short-align`: fixed-correspondence
metrics and correspondence alignment are separate top-level operations.
`align()` handles single, dense-batch, and heterogeneous-batch inputs;
`align_pairs()` handles sparse indexed pair batches.

```python
from tm_short_align import align, align_pairs, short_score, tm_score

values = tm_score(
    left,
    right,
    metric=("tm_score", "tm_short"),
)

result = align(
    left,
    right,
    correspondence="gapless",
    solver="approximate",
    metric="tm_short",
    coverage=0.8,
    detail=True,
)

sparse_scores = align_pairs(
    coordinates,
    offsets,
    pairs,
    correspondence="ordered",
    num_threads=0,
)

mapped = short_score(raw_tm, matched_length)
```

The stable package-root API is:

```python
from tm_short_align import (
    align,
    align_pairs,
    backend_info,
    short_score,
    tm_score,
)
```

- `tm_score()` evaluates an existing equal-length correspondence.
- `align()` optimizes an ordered or gapless correspondence.
- `align_pairs()` aligns sparse indexed node pairs while reusing each
  referenced node's alignment features.
- `short_score()` maps a fixed-`d0` raw TM score to production TM-short.
- `backend_info()` reports the fixed-correspondence native backend.

`tm_score()` and `align()` accept a single pair, a dense batch, or
heterogeneous coordinate lists. `align_pairs()` instead accepts flat
`coordinates`, node `offsets`, and an integer `(pair_count, 2)` pair array.
Referenced nodes are deduplicated and grouped by length, so each node's
SeedBank is built once and reused by every incident pair. Native indexed-pair
batches access unique coordinates and SeedBanks through node indices without
materializing pair-sized feature copies. Pair groups are then dispatched to
native batches and restored to input order. OpenMP parallelism
is across nodes during feature preparation and across pairs during alignment;
one pair is not internally parallelized. `num_threads=0` selects up to eight
threads automatically. Alignment scores, poses, RMSD values, correspondence
search, and detailed per-match distances are produced by the C++ backend;
Python does not recompute detail distances with NumPy. Both native extensions
are mandatory; missing, incomplete, or stale extensions fail during import
instead of selecting a Python fallback.

Production algorithm schedules are intentionally not exposed as public API.
There is no legacy compatibility layer: callers must use the package-root
functions above. See `docs/api.md` for the complete contract.

Coordinates and reusable feature buffers use `float32`. Numerically sensitive
accumulation, poses, distances, RMSD values, and final scores use `float64`.

The package uses scikit-build-core and CMake to build both mandatory pybind11
extensions. For local development, install or refresh the redirect editable
build with:

```bash
python -m pip install --no-build-isolation -e .
```

The persistent build directory makes subsequent native rebuilds incremental.
Build release artifacts with `python -m build`; this creates the wheel from the
generated sdist. The Python wrappers reject incompatible native binaries
through internal ABI guards.
