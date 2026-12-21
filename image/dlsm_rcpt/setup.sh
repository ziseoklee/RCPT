#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BENCHMARK_ROOT="$REPO_ROOT/image/dlsm_rcpt"
UPSTREAM="$BENCHMARK_ROOT/vendor/dlsm_official"
COMMIT="259c7673999e6d8ee982c8b34aa77f44bcf4240a"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$BENCHMARK_ROOT/vendor" "$BENCHMARK_ROOT/checkpoints" "$BENCHMARK_ROOT/data"
if [[ ! -f "$UPSTREAM/models/ncsnpp.py" ]]; then
  git clone https://github.com/chen-hao-chao/dlsm.git "$UPSTREAM"
  git -C "$UPSTREAM" checkout --detach "$COMMIT"
fi
# The source archive already includes the pinned model implementation. Do not
# overwrite its compatibility edits or require a .git directory to use it.

"$PYTHON_BIN" -m gdown 16LBqL_44yLurwTLZAZAm9OdN2UpbHCPM -O "$BENCHMARK_ROOT/checkpoints/cifar10_score_checkpoint.pth"
"$PYTHON_BIN" -m gdown 1BLewrKYoHZNinQHxA16NW4CyUScaYf1g -O "$BENCHMARK_ROOT/checkpoints/cifar10_classifier_checkpoint.pth"

# The reported application drivers use this public CIFAR-10 Parquet layout.
DATA_REVISION="0b2714987fa478483af9968de7c934580d0bb9a2"
for split in train test; do
  curl -L --fail --retry 3 \
    "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/$DATA_REVISION/plain_text/$split-00000-of-00001.parquet" \
    -o "$BENCHMARK_ROOT/data/cifar10_$split.parquet"
done
(
  cd "$BENCHMARK_ROOT/data"
  sha256sum --check <<'SHA256'
8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883  cifar10_train.parquet
841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de  cifar10_test.parquet
SHA256
)

sha256sum "$BENCHMARK_ROOT/checkpoints/"*.pth
printf 'Bundled DLSM upstream revision: %s\n' "$COMMIT"
