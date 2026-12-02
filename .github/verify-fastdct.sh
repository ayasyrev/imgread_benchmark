#!/usr/bin/env bash
set -euo pipefail
release="$RUN_DIR/env-control/bin/python"
candidate="$RUN_DIR/env-candidate/bin/python"
release_sha=$(jq -er .native_sha256 "$RUN_DIR/control-identity.json")
candidate_sha=$(jq -er .native_sha256 "$RUN_DIR/candidate-identity.json")
uv run --no-project --python "$release" python scripts/loader_fastdct_rgb.py \
    --native-sha256 "$release_sha" --output "$RUN_DIR/release.json" reference --manifest "$MANIFEST"
uv run --no-project --python "$candidate" python scripts/loader_fastdct_rgb.py \
    --native-sha256 "$candidate_sha" --output "$RUN_DIR/rgb.json" corpus --manifest "$MANIFEST" --release "$RUN_DIR/release.json"
uv run --no-project --python "$candidate" python scripts/loader_fastdct_rgb.py \
    --native-sha256 "$candidate_sha" --output "$RUN_DIR/oracle.json" oracle --djpeg "$DJPEG"
uv run --no-project --python "$candidate" python -m pytest -q tests/test_dataloader_fastdct.py tests/test_loader_fastdct_results.py
