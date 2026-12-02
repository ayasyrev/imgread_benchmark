#!/usr/bin/env bash
# Setup and run release/default and default/fastdct comparisons.
set -euo pipefail
bench=$(cd "$(dirname "$0")/.." && pwd)
cd "$bench"
: "${RUN_DIR:?New persistent run directory}"
: "${CONTROL_WHEEL:?Matched v0.3.0 wheel}"
: "${CANDIDATE_WHEEL:?Matched candidate wheel}"
: "${DEPENDENCY_PYTHON:?Interpreter of the historical benchmark environment}"
: "${MANIFEST:?DataLoader manifest from the baseline}"
export PYTHONPATH="$bench/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONWARNINGS='error::RuntimeWarning'
mkdir -p "$RUN_DIR"
case "${1-}" in
prepare)
    shared=$(uv run --no-project --python "$DEPENDENCY_PYTHON" python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    for name in control candidate; do
        wheel=$CONTROL_WHEEL
        if [[ $name == candidate ]]; then wheel=$CANDIDATE_WHEEL; fi
        env_dir="$RUN_DIR/env-$name"
        uv venv --python "$DEPENDENCY_PYTHON" "$env_dir"
        uv pip install --no-deps --offline --python "$env_dir/bin/python" "$wheel"
        local_site=$(uv run --no-project --python "$env_dir/bin/python" python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        # Both environments import exactly the same pinned benchmark dependencies.
        printf '%s\n' "$shared" > "$local_site/benchmark_dependencies.pth"
        uv run --no-project --python "$env_dir/bin/python" scripts/loader_fastdct_results.py identity "$wheel" > "$RUN_DIR/$name-identity.json"
    done
    cmp <(jq -S .dependencies "$RUN_DIR/control-identity.json") <(jq -S .dependencies "$RUN_DIR/candidate-identity.json")
    ;;
smoke|measure|repeat)
    action=$1
    lock=${MEASURE_LOCK:-/tmp/imgread-jpeg-plans-20261201.measure.lock}
    exec 9>>"$lock"
    flock -w "${LOCK_WAIT_SECONDS:-0}" 9 || { echo "Measurement host lock held" >&2; exit 75; }
    printf '%s %s lock acquired by PID %s\n' "$(date -Is)" "$action" "$$" >> "$RUN_DIR/scopes.log"
    systemctl --user show-environment > /dev/null
    unit=""
    cleanup() {
        [[ -n $unit ]] || return 0
        local state
        state=$(systemctl --user show "$unit.scope" -p ActiveState --value 2>/dev/null || true)
        case $state in inactive|"") ;; *) systemctl --user stop "$unit.scope";; esac
        systemctl --user show-environment >/dev/null
        state=$(systemctl --user show "$unit.scope" -p ActiveState --value 2>/dev/null || true)
        printf '%s %s end=%s\n' "$(date -Is)" "$unit" "${state:-unloaded}" >> "$RUN_DIR/scopes.log"
        case $state in inactive|"") unit="";; *) return 1;; esac
    }
    trap cleanup EXIT
    trap 'exit 130' HUP INT TERM
    cell() {
        local tag=$1 env_name=$2 reader=$3 manifest=$4 epochs=$5 batch=$6 status=0
        local cell_dir="$RUN_DIR/$tag"
        mkdir -p "$(dirname "$cell_dir")"
        mkdir "$cell_dir" "$cell_dir/workers"
        export IMGREAD_EXPECTED_NATIVE_SHA256
        IMGREAD_EXPECTED_NATIVE_SHA256=$(jq -er .native_sha256 "$RUN_DIR/$env_name-identity.json")
        export IMGREAD_WORKER_ATTESTATION_DIR="$cell_dir/workers"
        unit="loader-fastdct-$(basename "$tag")-$(date +%s)-$$"
        printf '%s %s start %s %s\n' "$(date -Is)" "$unit" "$tag" "$reader" >> "$RUN_DIR/scopes.log"
        systemd-run --user --scope --collect --unit="$unit" --expand-environment=no \
            --property=RuntimeMaxSec=5m --property=TimeoutStopSec=10s \
            --property=KillMode=control-group --property=SendSIGKILL=yes \
            uv run --no-project --python "$RUN_DIR/env-$env_name/bin/python" python -m imgread_benchmark dataloader \
            --reader "$reader" --manifest "$manifest" --storage memory --num-workers 2 --persistent-workers \
            --batch-size "$batch" --epochs "$epochs" --seed 0 --output "$cell_dir/result" > "$cell_dir/cell.log" 2>&1 || status=$?
        cleanup
        if [[ $status != 0 ]]; then cat "$cell_dir/cell.log" >&2; return "$status"; fi
        timeout --kill-after=2s 30s uv run --no-project --python "$RUN_DIR/env-$env_name/bin/python" \
            python scripts/loader_fastdct_results.py check "$cell_dir" "$reader" "$RUN_DIR/$env_name-identity.json" "$manifest" "$epochs" "$batch"
        printf '%s %s success\n' "$(date -Is)" "$tag"
    }
    if [[ $action == smoke ]]; then
        : "${FIXTURE_MANIFEST:?Small valid-JPEG smoke manifest}"
        cell smoke/control control imgread-turbo-default "$FIXTURE_MANIFEST" 2 2
        cell smoke/candidate-off candidate imgread-turbo-fastdct-off "$FIXTURE_MANIFEST" 2 2
        cell smoke/candidate-on candidate imgread-turbo-fastdct-on "$FIXTURE_MANIFEST" 2 2
    else
        comparisons=(release-default default-fastdct)
        orders=(ABBA BAAB)
        prefix=""
        summary=summary.json
        summary_args=()
        if [[ $action == repeat ]]; then
            case ${2-}/${3-} in release-default/ABBA|release-default/BAAB|default-fastdct/ABBA|default-fastdct/BAAB) ;; *) exit 2;; esac
            comparisons=("$2")
            orders=("$3")
            prefix="repeat-"
            summary="repeat-$2-$3-summary.json"
            summary_args=("$2" "$3")
            timeout --kill-after=2s 15s vmstat -y -t 1 5 > "$RUN_DIR/repeat-$2-$3-host-before.txt"
        fi
        for comparison in "${comparisons[@]}"; do
            for order in "${orders[@]}"; do
                for pos in 0 1 2 3; do
                    letter=${order:pos:1}
                    case "$comparison/$letter" in
                    release-default/A) env_name=control; reader=imgread-turbo-default;;
                    release-default/B|default-fastdct/A) env_name=candidate; reader=imgread-turbo-fastdct-off;;
                    default-fastdct/B) env_name=candidate; reader=imgread-turbo-fastdct-on;;
                    esac
                    cell "$prefix$comparison/$order-$pos-$letter" "$env_name" "$reader" "$MANIFEST" 5 16
                done
            done
        done
        timeout --kill-after=2s 30s uv run --no-project --python "$RUN_DIR/env-candidate/bin/python" \
            python scripts/loader_fastdct_results.py summarize "$RUN_DIR" "$MANIFEST" "${summary_args[@]}" > "$RUN_DIR/$summary"
    fi
    printf '%s %s lock released\n' "$(date -Is)" "$action" >> "$RUN_DIR/scopes.log"
    ;;
*) echo "Usage: $0 prepare|smoke|measure|repeat COMPARISON ORDER" >&2; exit 2;;
esac
