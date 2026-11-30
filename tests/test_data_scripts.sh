#!/bin/bash
# Checks the Python data converters against the C++ readers the engine uses:
# tiny random fvecs/ivecs -> fvecs_to_bin.py -> compared with bin/tests/test_io.
# Run from the repo root (make test does this).
set -euo pipefail

PY=${PYTHON:-python3}
TEST_IO=bin/tests/test_io
[ -x "$TEST_IO" ] || { echo "build $TEST_IO first (make tests)" >&2; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

"$PY" - "$TMP" <<'EOF'
import sys
import numpy as np
out = sys.argv[1]
rng = np.random.default_rng(0)

def write_vecs(path, x, bad_row=None):
    n, d = x.shape
    dims = np.full((n, 1), d, dtype=np.int32)
    if bad_row is not None:
        dims[bad_row] = d + 1
    np.hstack([dims, x.view(np.int32)]).tofile(path)

x = rng.standard_normal((1000, 16)).astype(np.float32)
write_vecs(f"{out}/x.fvecs", x)
write_vecs(f"{out}/g.ivecs", rng.integers(0, 1000, (50, 7), dtype=np.int32))
write_vecs(f"{out}/bad.fvecs", x, bad_row=500)
x_nan = x.copy(); x_nan[3, 4] = np.nan
write_vecs(f"{out}/nan.fvecs", x_nan)
# more rows than one 64K-row block, so the converters' block loops run twice
write_vecs(f"{out}/long.fvecs", rng.standard_normal((70000, 2)).astype(np.float32))
EOF

S=scripts/data
"$PY" $S/fvecs_to_bin.py "$TMP/x.fvecs" "$TMP/x.fbin" --expect-n 1000 --expect-d 16
"$PY" $S/fvecs_to_bin.py "$TMP/g.ivecs" "$TMP/g.ibin"
"$PY" $S/fvecs_to_bin.py "$TMP/x.fvecs" "$TMP/x300.fbin" --max-rows 300
"$PY" $S/crop_bin.py "$TMP/x.fbin" "$TMP/x_crop.fbin" --n 300
"$PY" $S/crop_bin.py "$TMP/x.fbin" "$TMP/x_mid.fbin" --n 100 --offset 900
"$PY" $S/bin_info.py "$TMP/x.fbin" --rows 1
"$PY" $S/bin_info.py "$TMP/g.ibin" --rows 1

"$PY" $S/fvecs_to_bin.py "$TMP/long.fvecs" "$TMP/long.fbin"
"$PY" $S/crop_bin.py "$TMP/long.fbin" "$TMP/long_crop.fbin" --n 66000
$TEST_IO --check-pair "$TMP/long.fvecs" "$TMP/long.fbin"
$TEST_IO --check-prefix "$TMP/long.fbin" "$TMP/long_crop.fbin"
$TEST_IO --check-pair "$TMP/x.fvecs" "$TMP/x.fbin"
$TEST_IO --check-pair "$TMP/g.ivecs" "$TMP/g.ibin"
$TEST_IO --check-prefix "$TMP/x.fbin" "$TMP/x_crop.fbin"
$TEST_IO --check-prefix "$TMP/x.fbin" "$TMP/x300.fbin"
# The offset crop must equal rows 900..999 of the original.
"$PY" - "$TMP" <<'EOF'
import sys, numpy as np
t = sys.argv[1]
full = np.fromfile(f"{t}/x.fbin", dtype=np.float32, offset=8).reshape(1000, 16)
mid = np.fromfile(f"{t}/x_mid.fbin", dtype=np.float32, offset=8).reshape(100, 16)
assert np.array_equal(full[900:], mid), "offset crop differs"
print("offset crop = rows [900, 1000): yes")
EOF

# Bad inputs must be rejected and leave no output behind.
expect_fail() {
  if "$@" >/dev/null 2>&1; then echo "FAIL: expected an error from: $*" >&2; exit 1; fi
}
expect_fail "$PY" $S/fvecs_to_bin.py "$TMP/bad.fvecs" "$TMP/bad.fbin"
expect_fail "$PY" $S/fvecs_to_bin.py "$TMP/nan.fvecs" "$TMP/nan.fbin"
expect_fail "$PY" $S/fvecs_to_bin.py "$TMP/x.fvecs" "$TMP/y.fbin" --expect-n 999
expect_fail "$PY" $S/crop_bin.py "$TMP/x.fbin" "$TMP/z.fbin" --n 1001
for f in bad.fbin nan.fbin y.fbin z.fbin; do
  [ ! -e "$TMP/$f" ] || { echo "FAIL: $f was left behind" >&2; exit 1; }
done
echo "[test_data_scripts] OK"
