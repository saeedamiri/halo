# Qwen3-4B CPU16 preparation

The official FineWeb-Edu comparison measured a **24.676×** increase in preparation throughput, from 3,714.4 to 91,659.0 input rows/s. The preparation clock includes loading the tokenizer and sample, encoding and packing, writing Arrow, and reopening the saved dataset. Whole-launch medians were 40.6 s for stock and 14.8 s for the optimized source. The paired comparison took 237.1 s. [Official report](artifacts/qwen3-4b-data-processing-cpu16/official-report.txt) · [Unrounded result](artifacts/qwen3-4b-data-processing-cpu16/results/result.json)

The preparation path verifies the tokenizer files and live tokenizer state. Native byte-level BPE encodes the prefix needed for packing and uses the standard tokenizer when a document falls outside native coverage. The streaming reader overlaps Parquet decoding with bounded, ordered packing work. The native best-fit decreasing packer and Arrow writer preserve the stock ordering and sequence boundaries. [Implementation guide](../agent-docs/data/dataset-preparation.md)

## Public checkouts

Clone the submission branch with LF checkout settings. Use a fresh directory on a mounted scratch volume for both worktrees.

```bash
set -e
git clone -c core.autocrlf=false -c core.eol=lf --single-branch --no-tags \
  --branch submit/opt-hf https://github.com/saeedamiri/halo.git qwen-cpu16
cd qwen-cpu16
base=d18283633f241412d888c2d9a3c3858698be38bd
evidence=competition/artifacts/qwen3-4b-data-processing-cpu16
neutral=$(python -B "$evidence/recreate-neutral.py")
test "$neutral" = ccfcdeb0ab649d9f244b318d552bfc74a2279fb2
test "$(git rev-parse "$neutral^{tree}")" = a20466472f9a7cf6365514c4a54542c202f17a38
git diff --exit-code "$neutral" HEAD -- . \
  ':(exclude)competition/submission.yaml' ':(exclude)competition/SUBMISSION.md' \
  ':(exclude)competition/GOLDEN_SOLUTION.md' \
  ':(exclude)competition/artifacts/qwen3-4b-data-processing-cpu16/**' \
  ':(exclude)tests/cpu/data/test_prepare_dataset_publish.py'
git diff --exit-code "$base" HEAD -- scripts/benchmarks/reference scripts/training
work=$(mktemp -d "${MOUNTED_SCRATCH:?}/qwen-cpu16.XXXXXXXX")
git worktree add --detach "$work/stock" "$base"
git worktree add --detach "$work/measured" "$neutral"
```

The reconstruction starts with the stock tree and takes the 13 measured paths from the submission. It verifies the tree and recreates the exact measured commit with the stock revision as its sole parent. The candidate adds the hand-in files and a test-only fix to the dataset publication fixture. That fixture now obtains its defaults from the production argument parser. The comparison and both cold runs used the neutral source. [Source and runtime pins](artifacts/qwen3-4b-data-processing-cpu16/preflight.json)

## One cold launch per checkout

Use the Linux amd64 Halo Blackwell 1.3.0 image at `public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`. Start an unprivileged shell with `taskset -c <cpu-list> bash`, selecting one logical CPU from each of 16 distinct guest-visible cores. The measured node had one RTX 6000 PRO and 23 CPUs of visible quota. The job completed in 15.77 minutes from start. The provider echoed the configured digest, and the registry manifest and Linux amd64 configuration were verified by digest. [Hardware record](artifacts/qwen3-4b-data-processing-cpu16/hardware.json)

Run the following inside that image from each of the stock and measured checkouts. Each invocation gets its own scratch and cache directories. The command also runs unchanged from the submission checkout.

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

Run in the same pinned image and CPU set. Set `STOCK_CHECKOUT` to the clean stock worktree, then run from the measured worktree. The row consumes the first 100,000 ordered `id,text` records in the pinned Parquet file, appends EOS, and uses 4,096-token best-fit decreasing packing. The row has no random seed. Stock builds the shared sample. The paired launches use the same read-only sample and tokenizer files. [FineWeb-Edu file](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet) · [Tokenizer revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Row config](../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

```bash
set -e
scratch=$(mktemp -d "${MOUNTED_SCRATCH:?}/qwen-pair.XXXXXXXX")
export HF_HOME="$scratch/hub" HF_DATASETS_CACHE="$scratch/datasets" XDG_CACHE_HOME="$scratch/cache"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
export TOKENIZERS_PARALLELISM=false
unset HF_TOKEN HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
unset OMP_NUM_THREADS RAYON_NUM_THREADS
kit=scripts/benchmarks/reference/compare.py
row=qwen3-4b-data-processing-cpu16
base=d18283633f241412d888c2d9a3c3858698be38bd
git diff --quiet "$base" HEAD -- scripts/benchmarks/reference
(
  cd "${STOCK_CHECKOUT:?}"
  test "$(git rev-parse HEAD)" = "$base"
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

Training follows the stock BF16 path. The row measures dataset preparation alone.
