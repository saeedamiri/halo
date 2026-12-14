# Qwen3-4B preparation and opt-in SFT

The official FineWeb-Edu comparison measured a **24.676×** increase in preparation throughput, from 3,714.4 to 91,659.0 input rows/s. The preparation clock includes loading the tokenizer and sample, encoding and packing, writing Arrow, and reopening the saved dataset. Whole-launch medians were 40.6 s for stock and 14.8 s for the optimized source. The paired comparison took 237.1 s. [Official report](artifacts/qwen3-4b-data-processing-cpu16/official-report.txt) · [Unrounded result](artifacts/qwen3-4b-data-processing-cpu16/results/result.json)

The preparation path verifies the tokenizer files and live tokenizer state. Native byte-level BPE encodes the prefix needed for packing and uses the standard tokenizer when a document falls outside native coverage. The streaming reader overlaps Parquet decoding with bounded, ordered packing work. The native best-fit decreasing packer and Arrow writer preserve the stock ordering and sequence boundaries. [Implementation guide](../agent-docs/data/dataset-preparation.md)

- [Reproduce the CPU16 result](#public-cpu-checkouts)
- [Verify the combined release](#combined-release-checks)
- [Reproduce the combined H200 grid](#reproduce-the-combined-h200-grid)
- [Review the earlier H200 diagnostic](#reproduce-the-4096x1-diagnostic)
- [Inspect the historical H200 grid](#replay-the-archived-report)

## Public CPU checkouts

Use the Linux amd64 Halo Blackwell 1.3.0 image at `public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c` with a writable scratch volume mounted. Run the setup and the CPU commands in the same unprivileged shell. Start it inside the container with `taskset -c <cpu-list> bash`, selecting one logical CPU from each of 16 distinct guest-visible cores.

Set `MOUNTED_SCRATCH` to the scratch volume's absolute path inside the container. The setup puts the clone and both worktrees under that mount, so Git can follow each worktree's metadata back to the clone.

```bash
set -e
work=$(mktemp -d "${MOUNTED_SCRATCH:?}/qwen-cpu16.XXXXXXXX")
git clone -c core.autocrlf=false -c core.eol=lf --single-branch --no-tags \
  --branch submit/opt-hf https://github.com/saeedamiri/halo.git "$work/source"
cd "$work/source"
base=d18283633f241412d888c2d9a3c3858698be38bd
cpu_release=1989640b180caa0b22aa3f4cc12ccfaab354c950
neutral=$(python -B competition/recreate-neutral.py cpu)
test "$neutral" = ccfcdeb0ab649d9f244b318d552bfc74a2279fb2
test "$(python -B competition/recreate-neutral.py cpu --source "$cpu_release")" = "$neutral"
test "$(python -B competition/artifacts/qwen3-4b-data-processing-cpu16/recreate-neutral.py)" = "$neutral"
git diff --exit-code "$neutral" "$cpu_release" -- . ':(exclude)competition' \
  ':(exclude)tests/cpu/data/test_prepare_dataset_publish.py'
git diff --exit-code "$cpu_release" HEAD -- halo/data tests/cpu/data \
  competition/artifacts/qwen3-4b-data-processing-cpu16 \
  ':(exclude)competition/artifacts/qwen3-4b-data-processing-cpu16/recreate-neutral.py'
git diff --exit-code "$base" HEAD -- scripts/benchmarks/reference
git worktree add --detach "$work/stock" "$base"
git worktree add --detach "$work/measured" "$neutral"
```

The reconstruction takes the 13 measured paths from the checkout and verifies the tree `a20466472f9a7cf6365514c4a54542c202f17a38`. Both the CPU release and the combined checkout reconstruct the same measured commit. The preparation implementation and reference kit are identical between those checkouts. The CPU release also includes a publication fixture that takes its defaults from the production argument parser. The official timed comparison and both original cold runs used the measured source. [CPU source and runtime pins](artifacts/qwen3-4b-data-processing-cpu16/preflight.json)

## One cold launch per checkout

The measured node had one RTX 6000 PRO and 23 CPUs of visible quota. The job completed in 15.77 minutes from start. The provider echoed the configured digest, and the registry manifest and Linux amd64 configuration were verified by digest. [Hardware record](artifacts/qwen3-4b-data-processing-cpu16/hardware.json)

Run the following from `"$work/stock"` and again from `"$work/measured"`. Each invocation gets its own scratch and cache directories. The command also runs unchanged from the submission checkout.

```bash
(
  set -e
  scratch=$(mktemp -d "${MOUNTED_SCRATCH:?}/qwen-cold.XXXXXXXX")
  export HOME="$scratch/home" XDG_CACHE_HOME="$scratch/cache" TMPDIR="$scratch/tmp"
  export REF_ROOT="$scratch/data" HF_HOME="$scratch/hub" HF_DATASETS_CACHE="$scratch/datasets"
  mkdir -p "$HOME" "$TMPDIR"
  unset HF_TOKEN HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
  unset OMP_NUM_THREADS RAYON_NUM_THREADS
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
  export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
  time python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
)
```

The stock command took 70.846 s and the optimized command took 44.779 s, including public downloads and preparing the data. Both produced the same ordered batch digest. Save the `REFERENCE_RESULT` line and `$REF_ROOT/measure/qwen3-4b-data-processing-cpu16/sample/measure.json` for each arm. [Cold receipts](artifacts/qwen3-4b-data-processing-cpu16/cold.json) ·
[Cold launch and command logs](artifacts/qwen3-4b-data-processing-cpu16/cold)

## Paired reference comparison

Run in the same pinned image and CPU set using the checkouts from the setup above. The row consumes the first 100,000 ordered `id,text` records in the pinned Parquet file, appends EOS, and uses 4,096-token best-fit decreasing packing. The row has no random seed. Stock builds the shared sample. The paired launches use the same read-only sample and tokenizer files. [FineWeb-Edu file](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet) · [Tokenizer revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Row config](../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

```bash
set -e
cd "$work/measured"
test "$(git rev-parse HEAD)" = "$neutral"
git diff --quiet "$base" HEAD -- scripts/benchmarks/reference
status=$(git status --porcelain)
test -z "$status"
scratch=$(mktemp -d "${MOUNTED_SCRATCH:?}/qwen-pair.XXXXXXXX")
export HF_HOME="$scratch/hub" HF_DATASETS_CACHE="$scratch/datasets" XDG_CACHE_HOME="$scratch/cache"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
export TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
unset OMP_NUM_THREADS RAYON_NUM_THREADS
kit=scripts/benchmarks/reference/compare.py
row=qwen3-4b-data-processing-cpu16
(
  cd "$work/stock"
  test "$(git rev-parse HEAD)" = "$base"
  status=$(git status --porcelain)
  test -z "$status"
  python -B "$kit" data "$row" --root "$scratch/paired"
)
python -B - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-4B-Instruct-2507",
    revision="cdbee75f17c01a7cc42f958dc650907174af0554",
    allow_patterns=[
        "config.json", "generation_config.json", "merges.txt", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json", "vocab.json",
    ],
    token=False,
)
PY
chmod a-w "$scratch"/paired/data/samples/*.parquet "$scratch"/paired/data/samples/*.parquet.sha256
chmod -R a-w "$HF_HOME"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B "$kit" run "$row" --base "$base" --repeats 3 --timeout 120 \
  --root "$scratch/paired" --out "$scratch/results"
python -B "$kit" report "$scratch/results"
```

The kit discards one warm-up per side and alternates the order of three timed pairs. It checks matching inputs, ordered block digests, consistency with the warm-up, and whether the preparation savings carry through to the whole launch. [Launch records](artifacts/qwen3-4b-data-processing-cpu16/results/sample) · [Tokenizer file hashes](artifacts/qwen3-4b-data-processing-cpu16/tokenizer-inputs.json)

Reopen the `train` split under each `$scratch/results/sample/<launch>/output/prepared` and compare the Arrow schemas and packing metadata after removing `created_at`. Each token list has 1 to 4,096 entries, and its positive sequence lengths sum to the token count. Calling `digest_rows(train, ["input_ids", "seq_lengths"])` from `scripts.benchmarks.reference.preparation` yields 22,199 rows, 90,590,358 tokens, and content SHA-256 `f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`. Its 87 ordered block digests match `batch_digests["0"]` in every recording. [Arrow readback receipts](artifacts/qwen3-4b-data-processing-cpu16/paired-artifacts.json)

## Verification scope

The official report and cold `measure.json` files retain their original bytes. The paired result and path-bearing records use `<scratch>` in place of the run's scratch root. The retained benchmark and test logs use the same
redaction. They use line feeds for progress updates and omit trailing whitespace. Every optimized launch reported
the native streaming path. [Paired benchmark log](artifacts/qwen3-4b-data-processing-cpu16/compare-run.log) ·
[Launch path evidence](artifacts/qwen3-4b-data-processing-cpu16/launch-paths.json)

On the measured source, Ruff and 72 focused data tests passed. The offline CPU conventions run had nine failures, 759 passes and four skips. [Original test results](artifacts/qwen3-4b-data-processing-cpu16/checks.json) ·
[Retained test logs](artifacts/qwen3-4b-data-processing-cpu16/checks)

The follow-up used the same pinned Halo image. A stock control with an empty cache reproduced the nine missing-fixture failures. The release tree passed Ruff, the full CPU conventions suite and the three touched CPU data modules after seeding the public test cache and removing the inherited MKL thread override. [Release check results and commands](artifacts/qwen3-4b-data-processing-cpu16/release-checks.md)

The CPU16 row measures dataset preparation. It runs with CUDA masked and never enters the SFT code.

## Combined release checks

The combined checkout passed Ruff and the offline CPU checks in the same pinned
Linux amd64 Halo Blackwell 1.3.0 image used for CPU16. The job ran on an RTX PRO 6000
Blackwell host with CUDA masked. The recorded image setting matched the public registry
manifest. [CPU-only release checks](artifacts/qwen3-4b-data-processing-cpu16/release-checks.md)

| Check | Combined release outcome |
| --- | --- |
| Empty-cache stock control | All nine expected offline `config.json` lookup failures reproduced |
| Public fixture seed | Four snapshots resolved, and the cache contents stayed stable during the checks |
| Ruff on touched Python paths | Passed |
| Full CPU conventions | 772 tests and 4,224 subtests passed, zero skips |
| Four touched CPU modules, including FP8 | 115 tests passed, zero skips |

The checked commit `cf33327dd7d665ad456713d8bc1b211bec775c18` uses the combined
release's exact file modes and blobs outside `competition/` and stock metadata
inside it. From `"$work/source"` in the [Blackwell setup](#public-cpu-checkouts),
rebuild that tree from the public checkout and verify the unchanged stock kit and fixtures.

```bash
set -e
cd "$work/source"
projected=$(python -B competition/recreate-neutral.py combined-grid)
test "$projected" = cf33327dd7d665ad456713d8bc1b211bec775c18
test "$(git rev-parse "$projected^{tree}")" = 5f248eb1dd0494251b5b664e5b01936c5d7df17d
git diff --exit-code "$base" HEAD -- scripts/benchmarks/reference tests/cpu/conventions tests/common tests/conftest.py
```

In the same shell, seed the four public fixtures in a fresh scratch cache before going
offline. The Ling default ref points to the pinned stock revision. To reproduce the
empty-cache control, first run the nine `conventions_failed_tests` selectors from the
[original CPU check record](artifacts/qwen3-4b-data-processing-cpu16/checks.json)
in `"$work/stock"` with `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1` and a separate empty Hub cache.
Expect seven full-attention and two linear-attention config lookup failures.

```bash
set -e
checks=$(mktemp -d "${MOUNTED_SCRATCH:?}/qwen-checks.XXXXXXXX")
export HOME="$checks/seed-home" HF_HOME="$checks/seed-home/hf" HF_HUB_CACHE="$checks/hub"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
unset HF_TOKEN HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE MKL_NUM_THREADS
mkdir -p "$HOME"
python -B - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from tests.common.models import (
    BAILING_MOE_LING_MINI, BAILING_MOE_RING_MINI, GPT_OSS_20B, PINNED_REVISIONS, QWEN3_0_6B,
)

config_files = ["config.json", "*.py"]
tokenizer_files = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "*.jinja"]
for repo, files in (
    (BAILING_MOE_LING_MINI, config_files), (BAILING_MOE_RING_MINI, config_files),
    (GPT_OSS_20B, tokenizer_files), (QWEN3_0_6B, tokenizer_files),
):
    revision = PINNED_REVISIONS.get(repo)
    snapshot_download(repo, revision=revision or "main", allow_patterns=files, token=False)
    if revision:
        ref = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + repo.replace("/", "--")) / "refs" / "main"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(revision, encoding="ascii")
PY

export HOME="$checks/test-home" TMPDIR="$checks/tmp" XDG_CACHE_HOME="$checks/cache"
export HF_HOME="$checks/test-hub-home" HF_DATASETS_CACHE="$checks/datasets"
mkdir -p "$HOME" "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HALO_TEST_REQUIRE_HUB_CACHE=1

python -B -m ruff check --no-cache halo/data/pipeline/coordinated_map.py halo/data/preprocessed \
  halo/kernels/fp8_dual_cast.py halo/kernels/fp8_linear.py halo/model_loading/qwen3_fp8.py \
  scripts/training/sft.py tests/cpu/data/test_parquet_snappy.py \
  tests/cpu/data/test_prepare_dataset_publish.py tests/cpu/data/test_qwen3_native_preparation.py \
  tests/cpu/model_loading/test_qwen3_fp8_sft.py tests/gpu/kernels/test_qwen3_fp8_linear.py tests/gpu/manifest.py
python -B -m pytest -q -m cpu -p no:cacheprovider -rfsE tests/cpu/conventions
python -B -m pytest -q -m cpu -p no:cacheprovider -rfsE \
  tests/cpu/data/test_parquet_snappy.py tests/cpu/data/test_prepare_dataset_publish.py \
  tests/cpu/data/test_qwen3_native_preparation.py tests/cpu/model_loading/test_qwen3_fp8_sft.py
```

Both combined H200 jobs used Halo Hopper 1.3.0 and passed all four registered GPU assertions
with zero skips. They cover layout casts, nonfinite casts, nonfinite products and installed
projections through a BF16 optimizer update and state reload. The earlier diagnostic used
the same runtime files and an older CPU publication test fixture. [Combined GPU checks](artifacts/qwen3-4b-sft-combined/device-check.txt) · [Earlier diagnostic](artifacts/qwen3-4b-sft-4096x1-diagnostic/README.md)

## How the training path works

Set `HALO_QWEN3_SFT_FP8_DUAL=1` to enable selected FP8 products for supported single-rank, dense Qwen3 full SFT on H200. One cast writes the input in row and column layouts with a shared scale. Forward and backward matrix products return BF16. Halo warms the products before installing the projections and keeps the original BF16 parameters and AdamWBF16 moments. The default is stock BF16. Unsupported configurations and unwarmed shapes use BF16 with a warning. [Cast](../halo/kernels/fp8_dual_cast.py) · [Products](../halo/kernels/fp8_linear.py) · [Installation](../halo/model_loading/qwen3_fp8.py)

## Reproduce the combined H200 grid

The full stock SFT grid measured **11.45% higher steady throughput** across nine fitting shapes on one H200. Both revisions ran out of memory at 32k. A separate cold `4096x1` pair published 260.575 seconds after job start, before the 7,248.9-second grid. Full training duration is unmeasured. [All points and stock checks](artifacts/qwen3-4b-sft-combined/report.txt) · [Cold clocks and four-launch estimate](artifacts/qwen3-4b-sft-combined/README.md#early-cold-pair)

Use the Linux amd64 Halo Hopper 1.3.0 image at `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` with one visible H200. Set `MOUNTED_SCRATCH` to a writable volume mounted at that absolute path inside the container. Run the blocks in the same shell. The clone, both worktrees and the scratch caches live under that mount.

```bash
set -e
work=$(mktemp -d "${MOUNTED_SCRATCH:?}/qwen-sft-grid.XXXXXXXX")
git clone -c core.autocrlf=false -c core.eol=lf --single-branch --no-tags \
  --branch submit/opt-hf https://github.com/saeedamiri/halo.git "$work/source"
cd "$work/source"
base=d18283633f241412d888c2d9a3c3858698be38bd
combined=$(python -B competition/recreate-neutral.py combined-grid)
test "$combined" = cf33327dd7d665ad456713d8bc1b211bec775c18
test "$(git rev-parse "$combined^{tree}")" = 5f248eb1dd0494251b5b664e5b01936c5d7df17d
git diff --exit-code 199dfec6da442171519841e6f8a56ebd85da3bd9 "$combined" -- . ':(exclude)competition'
git diff --exit-code "$combined" HEAD -- . ':(exclude)competition'
git diff --exit-code "$base" "$combined" -- competition scripts/benchmarks/reference
git worktree add --detach "$work/stock" "$base"
git worktree add --detach "$work/combined" "$combined"
```

The stock kit fetches [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) and [UltraChat `train_sft`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a) at pinned revisions. Both seeds are 42. The row runs 100 completion-only updates with Liger and FlashAttention 3, with PEFT and gradient checkpointing off. The paired run builds canonical data on stock for both sides. [Stock row config](../scripts/benchmarks/reference/configs/qwen3-4b-sft-1gpu.yaml)

```bash
set -e
run_h200() (
  tree=$1
  scratch=$2
  shift 2
  cd "$tree"
  export HOME="$scratch/home" TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache"
  export HF_HOME="$scratch/hf" HF_DATASETS_CACHE="$scratch/datasets"
  export TRITON_CACHE_DIR="$scratch/triton" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
  export CUDA_CACHE_PATH="$scratch/cuda" HALO_DATA_ROOT="$scratch" PYTHONPATH="$PWD"
  export CUDA_HOME=/usr/local/cuda CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64/stubs
  export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas" TRITON_CUOBJDUMP_PATH="$CUDA_HOME/bin/cuobjdump"
  export TRITON_NVDISASM_PATH="$CUDA_HOME/bin/nvdisasm" TRITON_CUDACRT_PATH="$CUDA_HOME/include"
  export TRITON_CUDART_PATH="$CUDA_HOME/include" TRITON_CUPTI_LIB_PATH="$CUDA_HOME/lib64"
  export TRITON_CUPTI_INCLUDE_PATH="$CUDA_HOME/include" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  export HALO_QWEN3_SFT_FP8_DUAL=1 GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 PYTHONDONTWRITEBYTECODE=1
  unset HF_TOKEN HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
  mkdir -p "$HOME" "$TMPDIR"
  test -z "$(git status --porcelain --untracked-files=all)"
  "$@"
)

kit=scripts/benchmarks/reference/compare.py
row=qwen3-4b-sft-1gpu
run_h200 "$work/combined" "$work/device" \
  torchrun --standalone --nproc_per_node=1 tests/gpu/kernels/test_qwen3_fp8_linear.py

for side in stock combined; do
  scratch="$work/cold-$side"
  time run_h200 "$work/$side" "$scratch" python -B -u "$kit" measure "$row" \
    --point 4096x1 --root "$scratch/data" --out "$scratch/out"
done

sweep="$work/grid"
run_h200 "$work/combined" "$sweep" python -B -u "$kit" run "$row" \
  --base "$base" --points all --repeats 3 --root "$sweep/data" --out "$sweep/reference"
run_h200 "$work/combined" "$sweep" python -B -u "$kit" report "$sweep/reference"
```

### Replay the combined report

From the public clone root, run these commands with the pinned image's Python. Report replay uses the archived result and needs no GPU or data downloads.

```bash
set -e
archive=competition/artifacts/qwen3-4b-sft-combined
(cd "$archive" && sha256sum -c SHA256SUMS)
report=$(mktemp)
trap 'rm -f -- "$report"' EXIT
python -B scripts/benchmarks/reference/compare.py report "$archive/reference" > "$report"
cmp "$archive/report.txt" "$report"
```

## Reproduce the 4096x1 diagnostic

In the earlier combined diagnostic at 4,096 tokens and batch one, the steady rate rose **2.99% cold** and **3.76% cached**. The first comparable pair finished 406.975 seconds after job start, and all four commands finished after 462.073 seconds. Cold command wall time was **10.46% slower**, and cached wall time was **0.27% faster**. The steady clock covers steps 6–100. The wall clock includes work such as downloads and model loading. [Absolute rates and clocks](artifacts/qwen3-4b-sft-4096x1-diagnostic/README.md)

Both combined launches activated 180 projections with zero fallback markers. All four launches used the same 100 ordered rows and exact labels and batch digests. Each of the 398 optimizer parameters was stepped once per update. The device test verified BF16 weights and moments through an optimizer step and state reload. The stock loss bands passed using the two stock launches as the reference. The step-one band has a 1% minimum widening, and the later band has a 5% minimum at this shape, with the same stock spread rule. Each combined launch's mean loss over steps 2–100 was within 0.5% of the stock average. These checks cover the measured recipe and window. [Stock loss checks](../scripts/benchmarks/reference/judging.py) · [Diagnostic summary](artifacts/qwen3-4b-sft-4096x1-diagnostic/diagnostic.json)

Use the [same Hopper image and scratch setup](#reproduce-the-combined-h200-grid) as the combined grid. Run both blocks in the same container shell. The diagnostic source uses the earlier CPU publication fixture.

```bash
set -e
work=$(mktemp -d "${MOUNTED_SCRATCH:?}/qwen-sft.XXXXXXXX")
git clone -c core.autocrlf=false -c core.eol=lf --single-branch --no-tags \
  --branch submit/opt-hf https://github.com/saeedamiri/halo.git "$work/source"
cd "$work/source"
base=d18283633f241412d888c2d9a3c3858698be38bd
combined=$(python -B competition/recreate-neutral.py combined-sft)
test "$combined" = 7c979ce2d04f46db8ab34073249c795dbe9e549f
test "$(git rev-parse "$combined^{tree}")" = d5bf85bd64be8b5cea59a1575b82c6a2b97be7d2
git diff --exit-code "$combined" HEAD -- . ':(exclude)competition' \
  ':(exclude)tests/cpu/data/test_prepare_dataset_publish.py'
git worktree add --detach "$work/stock" "$base"
git worktree add --detach "$work/combined" "$combined"
test "$(git -C "$work/stock" rev-parse HEAD)" = "$base"
test "$(git -C "$work/combined" rev-parse HEAD)" = "$combined"
```

```bash
set -e
for side in stock combined; do
  (
    cd "$work/$side"
    scratch="$work/caches/$side"
    arm_root="$scratch/reference"
    export HOME="$scratch/home" TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/xdg"
    export HF_HOME="$scratch/hub" HF_DATASETS_CACHE="$scratch/datasets"
    export TRITON_CACHE_DIR="$scratch/triton" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
    export CUDA_CACHE_PATH="$scratch/cuda" HALO_DATA_ROOT="$scratch" REF_ROOT="$arm_root"
    export CUDA_HOME=/usr/local/cuda
    export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas" TRITON_CUOBJDUMP_PATH="$CUDA_HOME/bin/cuobjdump"
    export TRITON_NVDISASM_PATH="$CUDA_HOME/bin/nvdisasm" TRITON_CUDACRT_PATH="$CUDA_HOME/include"
    export TRITON_CUDART_PATH="$CUDA_HOME/include" TRITON_CUPTI_LIB_PATH="$CUDA_HOME/lib64"
    export TRITON_CUPTI_INCLUDE_PATH="$CUDA_HOME/include" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
    unset HF_TOKEN HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
    mkdir -p "$HOME" "$TMPDIR"
    for mode in cold cached; do
      launch_out="$scratch/$mode"
      time CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
        HALO_QWEN3_SFT_FP8_DUAL=1 python -B scripts/benchmarks/reference/compare.py \
        measure qwen3-4b-sft-1gpu --point 4096x1 --root "$arm_root" --out "$launch_out"
    done
  )
done
```

Compare each `REFERENCE_RESULT` line and the `recording.json` under each launch output. In each recording, `halo_commit` should match `$base` for stock or `$combined` for the combined checkout. The kit builds canonical rows separately for each checkout and should yield the same `canonical.jsonl.sha256` in both arms. Check the update count, data order, labels, batch digests and losses against the [diagnostic summary](artifacts/qwen3-4b-sft-4096x1-diagnostic/diagnostic.json). In the combined launch log, look for `Enabled dual-layout FP8 compute on 180 Qwen3 SFT projections`. The registered [GPU test](../tests/gpu/kernels/test_qwen3_fp8_linear.py) runs on the combined checkout with the same toolkit settings and its own scratch caches using `PYTHONPATH="$PWD" torchrun --standalone --nproc_per_node=1 tests/gpu/kernels/test_qwen3_fp8_linear.py`.

## Replay the archived report

The earlier H200 sweep compared stock with the FP8-only revision `ad84ca3182692d1cab06117002dcdc6edae4b8a0`. The stock kit reported **1.11168×** (+11.17%) steady throughput across nine fitting shapes, with three repeats per side. It assigned a factor of 1.0 to the two small batch-one slowdowns that fell within its noise margin.

| Sequence × batch | Stock tokens/s/GPU | FP8-only tokens/s/GPU | Raw rate change |
| --- | ---: | ---: | ---: |
| 1,024 × 1 | 7,131.45 | 6,930.28 | −2.82% |
| 1,024 × 16 | 21,298.97 | 25,607.48 | +20.23% |
| 2,048 × 1 | 13,787.20 | 13,640.83 | −1.06% |
| 2,048 × 12 | 20,768.90 | 25,012.92 | +20.43% |
| 4,096 × 1 | 16,730.29 | 17,201.08 | +2.81% |
| 4,096 × 6 | 19,508.43 | 23,022.79 | +18.01% |
| 8,192 × 1 | 16,207.32 | 18,461.01 | +13.91% |
| 8,192 × 3 | 17,170.81 | 19,955.16 | +16.22% |
| 16,384 × 1 | 13,760.77 | 15,342.97 | +11.50% |
| 32,768 × 1 | OOM | OOM | — |

At 16k the largest batch was one, so both row entries share the same measurement. At 32k both entries share the paired out-of-memory result at batch one. All fitting points passed the stock checks. The archived job finished stock fit search 2,032.969 seconds after job start, past the 30-minute limit and before any scored pairs. The sweep itself took 7,722.9 seconds. The grid describes that earlier revision. [Official historical report](artifacts/qwen3-4b-sft-1gpu/report.txt)

Verify the archive and replay its report from the clone root with the pinned image's Python. Report replay uses the saved result and requires no GPU or data downloads. Reconstruct the historical source if you need to inspect the exact training checkout.

```bash
set -e
archive=competition/artifacts/qwen3-4b-sft-1gpu
(cd "$archive" && sha256sum -c SHA256SUMS)
report=$(mktemp)
trap 'rm -f -- "$report"' EXIT
python -B scripts/benchmarks/reference/compare.py report "$archive/reference" > "$report"
cmp "$archive/report.txt" "$report"
python -B competition/recreate-neutral.py historical-sft
```

[Historical archive inventory](artifacts/qwen3-4b-sft-1gpu/README.md) · [Stock reference commands](../agent-docs/optimization/reference-benchmarks.md#commands)
