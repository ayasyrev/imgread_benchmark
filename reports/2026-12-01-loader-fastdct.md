# Public fastdct in imgread.Loader on the Imagenette DataLoader

The public `Loader(fastdct=True)` improved throughput over `fastdct=False` in all four adjacent pairs. The ABBA block gained **1.74%** and the reverse BAAB block gained **2.84%**. On the ordinary path, the first block and a diagnostic repeat of the reverse block gave **−0.04%** and **−0.83%**, with two positive and two negative pairs. This one-host experiment cannot resolve a small ordinary-path change.

The control was rebuilt from the unmodified `v0.3.0` tag (`6c9307b`). The candidate was `e4005d4291fcba2781922c9a2a6337b52cb5778e` (tree `024e6ca54e1dfaf45ea65817d2194a6d80d0d5e2`). Both wheels used the same toolchain, vendor sources, settings and SIMD configuration. [Product change](https://github.com/ayasyrev/imgread/pull/13)

## Paired comparisons

In the release/default comparison, A is 0.3.0 and B is the candidate with `fastdct=False`. In the off/on comparison, A and B use the same candidate binary. Values are images/s for each cell in chronological order. A and B rates are the medians of their two cells. [Durations of all five epochs for each cell](fastdct/epochs.csv)

| Comparison | Order | Four cell rates | A rate | B rate | Paired changes | Median paired |
| --- | --- | --- | ---: | ---: | --- | ---: |
| Release/default | ABBA | 938.96, 943.91, 940.22, 945.94 | 942.45 | 942.06 | +0.53%, −0.60% | −0.04% |
| Release/default | BAAB | 941.38, 776.55, 931.18, 941.44 | 853.86 | 941.41 | +21.23%, +1.10% | +11.16% |
| Off/on | ABBA | 934.86, 948.21, 963.61, 944.29 | 939.58 | 955.91 | +1.43%, +2.05% | +1.74% |
| Off/on | BAAB | 976.58, 942.54, 943.00, 962.44 | 942.77 | 969.51 | +3.61%, +2.06% | +2.84% |

The 776.55 images/s release cell overlapped another CPU workload. The job used 262.766 CPU-seconds over 30.768 seconds of the cell's 42.172-second wall time. Another workload was also active. Warmup took 15.74 seconds and the four steady-state epochs took 5.58, 4.26, 5.72 and 4.53 seconds. The two jobs overlapped. Their separate contributions to the slowdown cannot be inferred from the epoch times.

## Diagnostic repeat of release/default BAAB

After the 16 prespecified cells, the entire affected block was repeated in a fresh directory. Before the repeat, the host was 93–94% idle in five one-second samples. Other small workloads were still present. The repeat produced 933.23, 952.57, 948.07 and 951.58 images/s. The release and candidate median rates were 950.32 and 942.40 images/s. The paired changes were **−2.03%** and **+0.37%**, with a median of **−0.83%**. For the first ABBA and the repeat BAAB, individual pairs span −2.03% to +0.53%. The +11.16% from the original reverse block includes the documented competing CPU workload. [Diagnostic cell durations](fastdct/epochs.csv)

All 20 measured cells completed successfully. Each of the 100 epochs delivered 3,925 images in 246 batches, with zero drops, identical order IDs and no unexpected warnings. All 40 worker records matched the expected native hashes and Loader modes. The three separate two-image smoke checks passed, as did all 14 adapter tests. All 23 DataLoader scopes ended inactive. The [native RGB acceptance results](2026-12-01-loader-fastdct-rgb.md) cover the corresponding pixel checks.

## Measurement

The input is the full-resolution Imagenette validation set in sorted relative filename order. Its 3,925 distinct original JPEGs (463,952,115 encoded bytes) were rechecked against content SHA-256 `4d920bc7ced156a4ebdc6e5c31e01c673f3853300162bd42ab59bcc991ce2e53`. The manifest file SHA-256 is `c32d3072fdcf0f2689aeab141291fd807bb03f180df1b9c9f3b5e42384d3a6c2`.

On a Ryzen 7 5800X, each independent CLI process preloaded the encoded bytes, then ran five epochs through two persistent spawn workers. Each worker reused a single `imgread.Loader` with explicit TurboJPEG, RGB uint8, safe limits, and one Torch CPU thread. The consumer used batch size 16, prefetch 2, ordered delivery, no shuffle and no pinning. The transform resized the short edge to 256 with bilinear antialiasing and center-cropped to 224. The cell rate is 3,925 divided by the median duration of epochs 1–4. Epoch 0 contains worker startup and is reported separately. Adjacent A/B and B/A cells form pairs. Each block effect is the median of the two paired percentage changes.

The release reader omitted the new keyword. The two candidate readers passed exactly `fastdct=False` and `fastdct=True`. The comparison wheels lived in separate virtual environments using the same Python 3.12.13, torch 2.14.1+cu130, torchvision 0.29.1+cu130 and shared benchmark dependencies. Every worker checked the SHA-256 of the native extension inside its own environment against the extension bytes extracted from the wheel. It checked the actual Loader configuration used for subsequent reads and verified that a RuntimeWarning raised an exception before the first sample. Reading the attestation files, hashing, and summarization are outside the reported steady-state timing.

| Build | Wheel SHA-256 | Native extension SHA-256 |
| --- | --- | --- |
| Matched v0.3.0 | `5e2d94d026ef5f31276a086eb08d629431b2dc8edec7ec27d29e69a3c6fab3f2` | `f46e98e79788686a13b4d6a476e86e1a027f5932bc83efd07f25f2d542aa4acd` |
| Candidate | `d8bd76fb2156de98393f2afc7e8a7da645c3352f847963e6a7e5d95e3599e803` | `fa873bd354cf01ec39bdff61b9ba16d7a184a5146909d638d104b62e54951799` |

## Repeat the comparison

Use Linux with a running user systemd manager, two TurboJPEG-enabled CPython 3.12 wheels built with matching flags and a shared benchmark dependency interpreter. The original run used Torch 2.14.1 and torchvision 0.29.1; the three fastdct readers also support the repository's default pair (2.10.0 and 0.25.0). Compare wheels within a single dependency profile. The [RGB check](2026-12-01-loader-fastdct-rgb.md) describes the independent pixel comparisons.

Set `CONTROL_WHEEL`, `CANDIDATE_WHEEL` and `DEPENDENCY_PYTHON` to absolute paths. Use a new run directory and point `IMAGENETTE_VAL` at the extracted full-resolution Imagenette `val` directory.

```bash
export RUN_DIR="$(mktemp -d)"
export MANIFEST="$RUN_DIR/manifest.json" FIXTURE_MANIFEST="$RUN_DIR/fixture.json"
export PYTHONPATH="$PWD/src"
uv run --no-project --python "$DEPENDENCY_PYTHON" python scripts/loader_fastdct_results.py manifest "$IMAGENETTE_VAL" > "$MANIFEST"
uv run --no-project --python "$DEPENDENCY_PYTHON" python scripts/loader_fastdct_results.py manifest tests/test_imgs > "$FIXTURE_MANIFEST"
bash scripts/loader-fastdct-run.sh prepare
bash scripts/loader-fastdct-run.sh smoke
bash scripts/loader-fastdct-run.sh measure
# Optional new four-cell block in reverse order
bash scripts/loader-fastdct-run.sh repeat release-default BAAB
```

The [driver](../scripts/loader-fastdct-run.sh) runs each CLI cell in a five-minute scope. The [verifier](../scripts/loader_fastdct_results.py) accepts the archived manifest or validates the ordered encoded bytes and image dimensions after a dataset move. Each repeat requires four fresh execution IDs. Per-worker identity records, wheel and dependency inventories, warm-up times, cell results and both summaries are written under `RUN_DIR`.
