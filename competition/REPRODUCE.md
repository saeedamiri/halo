# Mistral Small 4 preparation reproduction

## Single-arm command

Use the command in [Submission](SUBMISSION.md#how-to-reproduce) separately on the declared base and the candidate. Start each arm with a distinct empty `REF_ROOT` and `HF_HOME` on mounted scratch outside the checkout. Use the same idle node and 16 pinned CPUs. Record the full command duration including the public downloads and data build, and compare the reported `batch_digests_sha256` values.

The declared base and candidate have different reference kit trees. The public rules require a matching kit for a paired report. The single-arm command is available in both trees and its clean-checkout run is pending. [Pinned benchmark rules](https://github.com/whitecircle/halo/blob/e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9/README.md#measuring-an-optimization)

## Historical paired comparisons

Use the commits below from a checkout containing those Git objects. Run from a clean checkout at V3. `git rev-parse HEAD^{tree}` should print `9dd4fb740379effcff389517598be2c300511f04`. At each of the three commits, `git rev-parse <commit>:scripts/benchmarks/reference` should print `09c8f4c1b06a672e3583e3a4d0c115b70b0c533e`.

| Arm | Commit |
| --- | --- |
| Stock Halo | `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` |
| V2 R2 | `da028a20f728a69aa536dd2d5dc21fc01b6b4aa9` |
| V3 | `d46b1232b144af93e441bc01a5accf9164e34c78` |

The historical runs used the Linux amd64 Halo Blackwell 1.3.0 image at `public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`. Use a shell pinned with `taskset -c <cpu-list> bash` inside the image. Pick 16 logical CPUs from distinct guest-visible sibling groups, with an effective quota of at least 16 CPUs. Set `SCRATCH` to a new directory on a mounted volume outside the checkout with at least 32 GiB free. Record CPU topology, quota, runtime and compiler versions. Confirm that `halo.__file__` resolves inside the V3 checkout.

The row reads the first 100,000 ordered `id,text` rows of `sample/10BT/000_00000.parquet`, with ordered text SHA-256 `387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5`. It appends EOS and packs to 4,096 tokens with best-fit decreasing. The kit pins the dataset and tokenizer; stage only tokenizer and config assets. [Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT), [pinned tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d), [row config](../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

```bash
set -e
export PYTHONPATH="$PWD" HF_HOME="$SCRATCH/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
row=mistral-small-4-data-processing-cpu16
kit=scripts/benchmarks/reference/compare.py
sample=HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet
python -B "$kit" data "$row" --root "$SCRATCH/staging"
python -B - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    "mistralai/Mistral-Small-4-119B-2603",
    revision="a11f36bebf709121056b1dbcc943d1c6afbe494d",
    allow_patterns=[
        "SYSTEM_PROMPT.txt", "chat_template.jinja", "config.json", "consolidated.safetensors.index.json",
        "generation_config.json", "model.safetensors.index.json", "params.json", "processor_config.json",
        "tekken.json", "tokenizer.json", "tokenizer_config.json",
    ],
    token=False,
))
PY
chmod -R a-w "$HF_HOME"
for phase in stock incremental
do
  sample_dir="$SCRATCH/$phase/root/data/samples"
  mkdir -p "$sample_dir"
  cp "$SCRATCH/staging/data/samples/$sample" "$SCRATCH/staging/data/samples/$sample.sha256" "$sample_dir/"
  chmod a-w "$sample_dir/$sample" "$sample_dir/$sample.sha256"
done

unset OMP_NUM_THREADS RAYON_NUM_THREADS
export HALO_DATASET_NUM_PROC=16 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B "$kit" run "$row" --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 \
  --repeats 4 --timeout 60 --root "$SCRATCH/stock/root" --out "$SCRATCH/stock/results"
python -B "$kit" report "$SCRATCH/stock/results"
python -B "$kit" run "$row" --base da028a20f728a69aa536dd2d5dc21fc01b6b4aa9 \
  --repeats 4 --timeout 60 --root "$SCRATCH/incremental/root" --out "$SCRATCH/incremental/results"
python -B "$kit" report "$SCRATCH/incremental/results"
```

Check identical Parquet and sidecar hashes across both roots. Keep the kit's cold per-launch caches intact. The expected live tokenizer backend SHA-256 is `c97c4d00511df22846e9a39c2f164de0716f63188ad7874fe29e67283920110c`.

Retain both `result.json` files, reports, and all ten records and logs per phase. Check `inputs`, `batch_digests`, `cold_launches` and `whole_launch` in both reports. In each `recording.json`, the `OMP_NUM_THREADS` and `RAYON_NUM_THREADS` keys under `env` should both be null. The V3 legs should log `Using native prefix encoding for packed Parquet`. Keep all individual timed pairs and both order strata when summarizing the bake and whole-launch times. Exclude the warm-ups from the medians.

## Reopen the output

For each phase, reopen the `train` split from every `results/sample/<launch>/output/prepared` with `datasets.load_from_disk`. The launch directories are `warm-up-base`, `warm-up-head`, `base-1` through `base-4` and `head-1` through `head-4`.

Compare the Arrow schema and the JSON metadata across all artifacts after dropping `created_at` from the metadata. Verify the packed stamp, a maximum length of 4,096 and a stamp row count equal to the reopened count. Every packed row must contain between 1 and 4,096 IDs and have positive `seq_lengths` that sum to the row's ID count. Both columns must be integer lists without nulls.

Pass the reopened split and `["input_ids", "seq_lengths"]` to `digest_rows` from `scripts.benchmarks.reference.preparation`. Expect 22,345 rows, 91,192,682 IDs and the full ordered digest `89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6`. Match all 88 ordered blocks of up to 256 rows each to `batch_digests["0"]` in the corresponding recording. Serialize the map as `json.dumps({"0": blocks}, sort_keys=True, separators=(",", ":")).encode("ascii")`, with no trailing newline. The SHA-256 of those bytes should be `5e219dffa3f33b9685069b5ff47eec7b2e483cd683becd94f622ef85f7f91b43` in all 20 launches.
