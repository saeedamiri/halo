# Reproduce Mistral Small 4 CPU16 preparation

Use one Linux amd64 node with one RTX 6000 PRO and the public Halo Blackwell 1.3.0 image at `public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`. The measured node had 23 CPUs of visible quota. Select one logical CPU from each of 16 distinct guest-visible cores and start the shell with `taskset -c <cpu-list> bash` inside the image. The benchmark masks CUDA and uses 16 CPU workers. [Observed hardware and clocks](evidence/cpu16/hardware-evidence.json)

Use clean LF checkouts of stock `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and the [submission branch](https://github.com/saeedamiri/halo/tree/submit/opt-mistral). The measured optimized checkout was `499804eca971ccec29532cdd633bdd1c8c6f6b79`. The submission shares its Halo code, CPU data tests, reference kit and row configuration. Configure `core.autocrlf=false` and `core.eol=lf` before the first checkout. The reference kit makes its own stock export with these settings. [Source tree records](evidence/cpu16/README.md)

## Single-arm command

Run this from the root of each clean checkout in the pinned image. Set `MOUNTED_SCRATCH` to a mounted directory outside the checkout with at least 32 GiB free. Repeat the setup separately for each side so every cache starts empty.

```bash
set -e
cold_scratch=$(mktemp -d "${MOUNTED_SCRATCH:?}/mistral-cold.XXXXXXXX")
export HOME="$cold_scratch/home" XDG_CACHE_HOME="$cold_scratch/cache"
export REF_ROOT="$cold_scratch/data" HF_HOME="$cold_scratch/hub"
export HF_DATASETS_CACHE="$cold_scratch/datasets"
mkdir -p "$HOME"
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
```

Time the full manifest command, including public downloads and data build.

```bash
env -u OMP_NUM_THREADS -u RAYON_NUM_THREADS HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false python -B scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Keep both `REFERENCE_RESULT` lines and the `measure.json` files from `$REF_ROOT/measure/mistral-small-4-data-processing-cpu16/sample/`. The two clean commands took 69.05044016696047 s and 48.630216697987635 s on stock and the optimized tree. Both emitted the ordered batch digest `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`. [Cold evidence](evidence/cpu16/cold.json)

## Paired CPU16 comparison

The row takes the first 100,000 ordered `id,text` rows of `sample/10BT/000_00000.parquet`. It appends EOS and packs to 4,096 tokens with best-fit decreasing. Inputs are pinned by the reference kit. [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [Mistral Small 4 tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d) · [Row config](../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

Run the following from the optimized checkout on the same isolated node. Set `STOCK_CHECKOUT` to the clean stock checkout and `MOUNTED_SCRATCH` as above. The stock kit stages the common sample. A single pinned tokenizer snapshot supplies all paired launches.

```bash
set -e
scratch=$(mktemp -d "${MOUNTED_SCRATCH:?}/mistral-pair.XXXXXXXX")
export HF_HOME="$scratch/hub" HF_DATASETS_CACHE="$scratch/datasets" XDG_CACHE_HOME="$scratch/cache"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
kit=scripts/benchmarks/reference/compare.py
row=mistral-small-4-data-processing-cpu16
base=f08583f65e4bb927f0f3d61d6d16daaa01ef7824
git diff --quiet "$base" HEAD -- scripts/benchmarks/reference
(cd "${STOCK_CHECKOUT:?}" && test "$(git rev-parse HEAD)" = "$base" && python -B "$kit" data "$row" --root "$scratch/paired")
python -B - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "mistralai/Mistral-Small-4-119B-2603",
    revision="a11f36bebf709121056b1dbcc943d1c6afbe494d",
    allow_patterns=[
        "SYSTEM_PROMPT.txt", "chat_template.jinja", "config.json", "consolidated.safetensors.index.json",
        "generation_config.json", "model.safetensors.index.json", "params.json", "processor_config.json",
        "tekken.json", "tokenizer.json", "tokenizer_config.json",
    ],
    token=False,
)
PY
chmod a-w "$scratch"/paired/data/samples/*.parquet "$scratch"/paired/data/samples/*.parquet.sha256
chmod -R a-w "$HF_HOME"
unset OMP_NUM_THREADS RAYON_NUM_THREADS
export HALO_DATASET_NUM_PROC=16 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B "$kit" run "$row" --base "$base" --repeats 3 --timeout 120 \
  --root "$scratch/paired" --out "$scratch/results"
python -B "$kit" report "$scratch/results"
```

The kit discards one warm-up per side and alternates the order of the three timed pairs. It records preparation through the first reopen of the saved Arrow dataset. The whole launch includes Python startup and output verification. The paired `cold_launches` check compares the warm-up with the timed launches. The empty-cache command above has its own wall clock. [Official scored report](evidence/cpu16/official-report.txt)

## Check the saved rows

Retain the kit's result and all eight launch recordings. Reopen the `train` split from each launch's `output/prepared` directory. Compare Arrow schemas and packed metadata, omitting the metadata creation timestamp. Verify that every ID list has between 1 and 4,096 entries and that each list of positive sequence lengths sums to the row's ID count.

Use `digest_rows` from `scripts.benchmarks.reference.preparation` with `input_ids` and `seq_lengths`. Expect 22,345 rows, 91,192,682 token IDs and ordered content SHA-256 `89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6`. The 88 ordered blocks of up to 256 rows must match `batch_digests["0"]` in every launch recording. [Readback and launch records](evidence/cpu16/README.md#paired-runs)
