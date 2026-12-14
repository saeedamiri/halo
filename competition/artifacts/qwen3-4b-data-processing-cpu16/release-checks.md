# CPU release checks

The checks used the Linux amd64 Halo Blackwell 1.3.0 image with CUDA masked. The recorded image setting and the public registry manifest matched `public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`.

| Source | Git object |
| --- | --- |
| Stock base | `d18283633f241412d888c2d9a3c3858698be38bd` |
| Release source | `8c3c584f0c7c5af154d040982cd4f2c556e56333` |
| Checked release projection | `fef0244824b316b4c4a053ebf5025a58218e7d18` |
| Checked projection tree | `0429d2162cc392f218b041c53aea4d6b506681e6` |

The projection uses the release source outside `competition/` and the stock tree within it. The conventions suite, common fixtures and reference kit match stock. The projection includes the publication-test fixture update made after measurement. The benchmark and its post-measurement checks used the earlier measured checkout. [Benchmark source pins](preflight.json)

## Outcomes

The original post-measurement run recorded 9 convention failures, 759 passes and 4 skips. Ruff and 72 focused data tests passed. The follow-up empty-cache stock control ran exactly the same nine failed selectors. All nine failed during offline `config.json` lookup with `LocalEntryNotFoundError` and `OSError`. Seven requested the full-attention config and two requested the linear-attention config. [Original check record](checks.json)

An earlier seeded run resolved those cache errors and exposed two Gloo caller-thread failures. The same two tests then failed on stock with the same rank records. The test runner had set `MKL_NUM_THREADS=1`, so processes reported one intra-op thread despite the caller's `OMP_NUM_THREADS=3`.

| Final check | Observed outcome |
| --- | --- |
| Stock control with an empty offline cache | All 9 expected cache failures reproduced |
| Public fixture seed | Exit 0, cache content stable across the offline checks |
| Ruff on touched Python paths | Exit 0 |
| Full CPU conventions | 772 passed, 4,213 subtests passed, 0 skipped |
| Three touched CPU data modules | 94 passed, 0 skipped |

Both source checkouts stayed clean. The throughput result comes from the earlier paired benchmark.

## Verification commands

Use the stock fixture roster. In a separate scratch Hub cache, fetch `config.json` and the associated Python modules for `inclusionAI/Ling-mini-2.0` and `inclusionAI/Ring-mini-linear-2.0`. Map Ling's default cache ref to the revision pinned in the stock model definitions. Fetch tokenizer files and configs for `Qwen/Qwen3-0.6B` and `unsloth/gpt-oss-20b-BF16`. These downloads use public files with no credentials or model weights. [Stock fixture roster](../../../tests/common/hub_seed.py) · [Stock model definitions](../../../tests/common/models.py)

From the clean release checkout in the pinned image, use a fresh test home and point `HF_HUB_CACHE` at that seeded scratch cache. Unset the MKL override so the Gloo tests can set their own OpenMP thread counts.

```bash
unset MKL_NUM_THREADS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HALO_TEST_REQUIRE_HUB_CACHE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false

python -B -m ruff check --no-cache halo/data/pipeline/coordinated_map.py halo/data/preprocessed \
  tests/cpu/data/test_parquet_snappy.py tests/cpu/data/test_prepare_dataset_publish.py \
  tests/cpu/data/test_qwen3_native_preparation.py
python -B -m pytest -q -m cpu -p no:cacheprovider -rfsE tests/cpu/conventions
python -B -m pytest -q -m cpu -p no:cacheprovider -rfsE \
  tests/cpu/data/test_parquet_snappy.py tests/cpu/data/test_prepare_dataset_publish.py \
  tests/cpu/data/test_qwen3_native_preparation.py
```
