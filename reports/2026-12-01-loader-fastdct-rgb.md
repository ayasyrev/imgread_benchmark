# Public Loader fastdct RGB checks, 1 December 2026

The reference RGB for each image came from the published imgread 0.3.0 wheel. The check used the original manifest and both JPEGli Q90 prepared stores from the four-mode experiment. It verified the input index digest, ordered JPEG content digest, image count, shape, writable contiguous uint8 output and every decoded RGB digest.

| Corpus | Images | Default matches release | Explicit False matches release | Fast auto matches fast TurboJPEG |
| --- | ---: | ---: | ---: | ---: |
| Original JPEG | 3,925 | 3,925 | 3,925 | 3,925 |
| Fixed 256² | 2,000 | 2,000 | 2,000 | 2,000 |
| Mixed sizes | 2,000 | 2,000 | 2,000 | 2,000 |

The default call omitted all optional parameters. Explicit False was checked with both default backend selection and an explicit TurboJPEG backend. Fast IDCT changed at least one RGB sample on every image in all three corpora. Every check rejected an unexpected runtime warning.

The fixture oracle used the candidate build's libjpeg-turbo utilities with ordinary chroma upsampling. All five DCT fixtures distinguished integer and fast IDCT. Each matched the corresponding independent decode for paths, path-list indexing and bytes in both RGB and BGR with both backends. The ten reference RGB digests also matched the retained fixtures from the earlier four-mode experiment. A valid CMYK JPEG triggered a successful fallback for each backend. The next native JPEG on the same fast Loader again matched the fast IDCT oracle.

The predictive lossless RGB fixture was encoded at 8 bits with predictor 1 and point transform 0. With either setting, djpeg and Loader reproduced every input sample. The initial fixture used a grayscale lossless input with forced RGB output, a conversion unsupported by djpeg. That invocation exited before the corpus checks. Its log is retained with the successful runs.

| Artifact | SHA-256 |
| --- | --- |
| Candidate wheel | `d8bd76fb2156de98393f2afc7e8a7da645c3352f847963e6a7e5d95e3599e803` |
| Installed native extension | `fa873bd354cf01ec39bdff61b9ba16d7a184a5146909d638d104b62e54951799` |
| Published 0.3.0 extension used for original reference | `29ad691a64aac8469270b0ff4afa990aab08db81d23df869f4562a8c624a3a00` |
| djpeg-static | `885674118c2970fa38d49f9864c28fc64b1eacc9896b3d6e31ea426c6a996333` |
| cjpeg-static | `5f4c420de84c85787b7527e707263336dbe02f85078b6d1414f3eb5d8f6785ce` |

[Corpus and fixture digests](fastdct/rgb.json) record ordered input hashes, counts and the native oracle. Each ordered RGB digest hashes the concatenated 32-byte per-image SHA-256 values. [DataLoader results](2026-12-01-loader-fastdct.md) cover the paired speed comparisons on the originals.

## Reproduce the pixel checks

Use the [RGB driver](../scripts/loader_fastdct_rgb.py) with separate native Python environments for released imgread 0.3.0 and the candidate with fastdct support. Both need NumPy and Pillow. Supply the native extension SHA-256 recorded from the matching wheel. Use a fresh output path for each command. Set `MANIFEST` as in the DataLoader report. To use a prepared JPEGli store for a fixed or mixed-size profile, replace `--manifest` with `--store` pointing to its directory containing `data.bin` and `index.json`.

```bash
uv run --no-project --python "$RELEASE_PYTHON" python scripts/loader_fastdct_rgb.py \
  --native-sha256 "$RELEASE_NATIVE_SHA" --output release.json reference --manifest "$MANIFEST"
uv run --no-project --python "$CANDIDATE_PYTHON" python scripts/loader_fastdct_rgb.py \
  --native-sha256 "$CANDIDATE_NATIVE_SHA" --output rgb.json corpus --manifest "$MANIFEST" --release release.json
uv run --no-project --python "$CANDIDATE_PYTHON" python scripts/loader_fastdct_rgb.py \
  --native-sha256 "$CANDIDATE_NATIVE_SHA" --output oracle.json oracle --djpeg "$DJPEG"
```

Use `djpeg-static` and its sibling `cjpeg-static` from the candidate's libjpeg-turbo build. The original RGB acceptance environment used Python 3.12.13, NumPy 2.5.3 and Pillow 12.3.0. CI also exercises both flags on the checked-in JPEGs with a released wheel as pixel reference.
