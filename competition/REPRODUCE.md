# Mistral Small 4 preparation reproduction

## Single-arm command

Run each arm in a clean checkout with LF line endings. The historical cold runs used stock `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and optimized `499804eca971ccec29532cdd633bdd1c8c6f6b79`. You need the retained neutral source repository to check out that exact optimized commit. Its Halo code and data tests match `67b67afd9173800c35715a7c8f483cba39a60efd`. For a final-tree measurement, use the exact final commit as the optimized arm.

Use the Linux amd64 Halo Blackwell 1.3.0 image at `public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`. On the same idle node, choose 16 logical CPUs from distinct guest-visible cores and use `taskset -c <cpu-list> bash` inside the image. From the root of each checkout, set `MOUNTED_SCRATCH` to a mounted volume outside the checkout with at least 32 GiB free. Run this setup again for the second arm so its directories start empty.

```bash
set -e
cold_scratch=$(mktemp -d "${MOUNTED_SCRATCH:?}/mistral-cold.XXXXXXXX")
export REF_ROOT="$cold_scratch/data" HF_HOME="$cold_scratch/hub"
export HF_DATASETS_CACHE="$cold_scratch/datasets" XDG_CACHE_HOME="$cold_scratch/cache"
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
```

Time the full command, including the public downloads and data build. The row sets 16 workers.

```bash
env -u OMP_NUM_THREADS -u RAYON_NUM_THREADS HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false python -B scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Compare `batch_digests_sha256` on the two `REFERENCE_RESULT` lines and keep both `measure.json` files from `$REF_ROOT/measure/mistral-small-4-data-processing-cpu16/sample/`. The two historical commands finished in about 72 and 46 seconds and produced the same digest, `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`. [Historical cold records](evidence/cpu16/cold.json)

## Paired CPU16 comparison

The measured source and stock used the same reference kit and pinned row config. Set `SCRATCH` to a fresh mounted directory outside the checkout. [Stage the sample and tokenizer files](#stage-the-inputs), then copy the sample and its SHA-256 sidecar into `$SCRATCH/paired/data/samples/`. Run the following in the measured checkout with the staged Hub cache on the same node. Retain the kit's per-launch outputs and logs.

```bash
unset OMP_NUM_THREADS RAYON_NUM_THREADS
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HALO_DATASET_NUM_PROC=16 TOKENIZERS_PARALLELISM=false
python -B scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 \
  --base f08583f65e4bb927f0f3d61d6d16daaa01ef7824 --repeats 3 --timeout 120 \
  --root "$SCRATCH/paired" --out "$SCRATCH/results"
python -B scripts/benchmarks/reference/compare.py report "$SCRATCH/results"
```

The historical report passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch`. Here `cold_launches` checks the warm-up against the timed launches from the paired run. Reopen the saved rows and compare the 88 blocks of ordered `input_ids` and `seq_lengths` to the launch recordings. Both revisions produced 22,345 packed rows and 91,192,682 token IDs. [Kit report and readback receipts](evidence/cpu16/README.md#paired-runs)

The original hosted release stayed withheld after the separate local scheduling limit was exceeded. The archived results apply to the historical measured source. A judged result on a different tree awaits organizer confirmation or a matched run. [Archive and release status](evidence/cpu16/README.md#archive-and-release) · [Pinned benchmark rules](https://github.com/whitecircle/halo/blob/e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9/README.md#measuring-an-optimization)

## Earlier paired comparisons

| Arm | Commit |
| --- | --- |
| Stock Halo | `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` |
| V2 R2 | `da028a20f728a69aa536dd2d5dc21fc01b6b4aa9` |
| V3 | `d46b1232b144af93e441bc01a5accf9164e34c78` |

Stock is the competition commit the optimization branch starts from and the base in the archived stock report. At each of the three commits, `git rev-parse <commit>:scripts/benchmarks/reference` prints `09c8f4c1b06a672e3583e3a4d0c115b70b0c533e`. The later rules revision updates the kit's `preparation.py`. The measurements below use the three pinned commits. [Pinned benchmark rules](https://github.com/whitecircle/halo/blob/e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9/README.md#measuring-an-optimization)

The archived stock report measured 4,420.3 and 20,651.1 input rows per second, with median bake times of 22.623 s and 4.8425 s and whole-launch medians of 36.35 s and 18.80 s. The V2 R2 comparison measured median bake times of 19.276 s and 4.826 s, with whole-launch medians of 33.25 s and 18.70 s. V3 won every timed pair. The bake clock ran from the start of preparation through the first reopen of the published Arrow artifact. The whole-launch clock also included process startup and output verification. The dataset and tokenizer were staged, and the archive lacks the first provider chunk timestamp needed for an exact release-clock check. [Archived comparison](comparison.json)

Set `SOURCE` to an existing local repository with those commits and `CHECKOUT_ROOT` to a directory for the two new checkouts. From Bash on the host, create the checkouts with LF line endings. The clone stores the Git settings before the first checkout, and the kit's base export uses those settings too.

```bash
set -e
stock=f08583f65e4bb927f0f3d61d6d16daaa01ef7824
v3=d46b1232b144af93e441bc01a5accf9164e34c78
checkout_lf() {
  local changes
  git clone --no-checkout --config core.autocrlf=false --config core.eol=lf "$SOURCE" "$1"
  git -C "$1" checkout --detach "$2"
  changes=$(git -C "$1" status --porcelain)
  test -z "$changes"
}
checkout_lf "$CHECKOUT_ROOT/stock" "$stock"
checkout_lf "$CHECKOUT_ROOT/v3" "$v3"
test "$(git -C "$CHECKOUT_ROOT/v3" rev-parse 'HEAD^{tree}')" = 9dd4fb740379effcff389517598be2c300511f04
```

The earlier runs used the image and CPU placement described under [Single-arm command](#single-arm-command). Set `SCRATCH` to a new directory on a mounted volume outside the checkout with at least 32 GiB free. Record CPU topology, quota, runtime and compiler versions. Confirm that `halo.__file__` resolves inside the V3 checkout.

For the paired runs, start the image from the V3 checkout and run the following block at its root before staging any inputs. The kit hashes files and symlink targets from the mounted checkout and its own `git archive` export of each base. Tree IDs and a clean Git status can match even when a Windows checkout has CRLF files. This preflight uses the same byte comparison, including the row config, helper modules and package files. It stops on the first base with a mismatch. If it fails, create a fresh LF checkout and repeat the check.

```bash
set -e
row=mistral-small-4-data-processing-cpu16
stock=f08583f65e4bb927f0f3d61d6d16daaa01ef7824
incremental=da028a20f728a69aa536dd2d5dc21fc01b6b4aa9
python -B - "$SCRATCH" "$row" "$stock" "$incremental" <<'PY'
import sys
from pathlib import Path

from scripts.benchmarks.reference.compare import REPO_ROOT, _base_tree_and_kit, _require_row
from scripts.benchmarks.reference.judging import changed_kit_files
from scripts.benchmarks.reference.provenance import ensure_git_trusts_checkout

scratch, row, stock, incremental = sys.argv[1:]
ensure_git_trusts_checkout(REPO_ROOT)
config = _require_row(row)["config"]
for phase, base in (("stock", stock), ("incremental", incremental)):
    _, kit = _base_tree_and_kit(base, Path(scratch) / phase / "root", config)
    if changed := changed_kit_files({"kit": kit}):
        raise SystemExit(f"{phase}: {len(changed)} kit byte mismatches, including {', '.join(changed[:10])}")
    print(f"{phase}: {len(kit)} kit paths match the base export")
PY
```

### Stage the inputs

The row reads the first 100,000 ordered `id,text` rows of `sample/10BT/000_00000.parquet`, with ordered text SHA-256 `387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5`. It appends EOS and packs to 4,096 tokens with best-fit decreasing. The kit pins the dataset and tokenizer. Stage the tokenizer and config files, and let the kit build the dataset sample. [Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [Pinned tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d) · [Row config](../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

Run the staging block in the checkout for the comparison you are repeating.

```bash
set -e
export PYTHONPATH="$PWD" HF_HOME="$SCRATCH/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
kit=scripts/benchmarks/reference/compare.py
row=mistral-small-4-data-processing-cpu16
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
```

For the [paired CPU16 comparison](#paired-cpu16-comparison), copy the sample and its sidecar from `$SCRATCH/staging/data/samples/` into the paired root. To repeat the two earlier comparisons, continue in the same shell after the earlier byte comparison passes.

```bash
sample=HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet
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
python -B "$kit" run "$row" --base "$stock" \
  --repeats 4 --timeout 60 --root "$SCRATCH/stock/root" --out "$SCRATCH/stock/results"
python -B "$kit" report "$SCRATCH/stock/results"
python -B "$kit" run "$row" --base "$incremental" \
  --repeats 4 --timeout 60 --root "$SCRATCH/incremental/root" --out "$SCRATCH/incremental/results"
python -B "$kit" report "$SCRATCH/incremental/results"
```

Check identical Parquet and sidecar hashes across both roots. Keep the kit's cold per-launch caches intact. The expected live tokenizer backend SHA-256 is `c97c4d00511df22846e9a39c2f164de0716f63188ad7874fe29e67283920110c`.

Retain both `result.json` files, reports, and all ten records and logs per phase. Check `inputs`, `batch_digests`, `cold_launches` and `whole_launch` in both reports. In each `recording.json`, the `OMP_NUM_THREADS` and `RAYON_NUM_THREADS` keys under `env` should both be null. The V3 legs should log `Using native prefix encoding for packed Parquet`. Keep all individual timed pairs and both order strata when summarizing the bake and whole-launch times. Exclude the warm-ups from the medians.

## Reopen the output

For each phase, reopen the `train` split from every `results/sample/<launch>/output/prepared` with `datasets.load_from_disk`. The launch directories are `warm-up-base`, `warm-up-head`, `base-1` through `base-4` and `head-1` through `head-4`.

Compare the Arrow schema and the JSON metadata across all artifacts after dropping `created_at` from the metadata. Verify the packed stamp, a maximum length of 4,096 and a stamp row count equal to the reopened count. Every packed row must contain between 1 and 4,096 IDs and have positive `seq_lengths` that sum to the row's ID count. Both columns must be integer lists without nulls.

Pass the reopened split and `["input_ids", "seq_lengths"]` to `digest_rows` from `scripts.benchmarks.reference.preparation`. Expect 22,345 rows, 91,192,682 IDs and the full ordered digest `89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6`. Match all 88 ordered blocks of up to 256 rows each to `batch_digests["0"]` in the corresponding recording. Serialize the map as `json.dumps({"0": blocks}, sort_keys=True, separators=(",", ":")).encode("ascii")`, with no trailing newline. The SHA-256 of those bytes should be `5e219dffa3f33b9685069b5ff47eec7b2e483cd683becd94f622ef85f7f91b43` in all 20 launches.

## Windows diagnostic

| Arm | Commit |
| --- | --- |
| Earlier V3 preparation code | `b2df254f6eb39dcb004e0e5fa19f764e3cd408e7` |
| Follow-up | `67b67afd9173800c35715a7c8f483cba39a60efd` |

The earlier Windows arm has the same preparation source as the V3 arm in the archive. The diagnostic ran extracted functions on Windows 11 with Python 3.12.10, PyArrow 24.0.0, Tokenizers 0.23.1, Transformers 5.24.1 and GCC 16.1.0. It used the same ordered 100,000-document sample and all 11 original files from the pinned tokenizer release listed above. File checks and reads to warm the operating system cache took place before the clock. Each arm ran with ten workers, a queue window of 20, groups of 1,000 documents and a 4,096-token width with EOS.

Use fresh processes and fresh compiler outputs for each launch. Import `AutoTokenizer` and `PreTrainedTokenizerFast` on both arms before starting the clock. Discard one warm-up per arm. Run four pairs, alternating which revision goes first. Start timing just before tokenizer loading and stop after the Parquet reader and worker pool close with the ordered packed rows in memory. Count both compilations, encoder and fallback setup, reading the sample, encoding and packing. Digest the output outside the clock. The Windows probe adapted native exports for the compiler and exercised the extracted functions directly.

| Timed pair in run order | Earlier V3 (s) | Follow-up (s) |
| --- | ---: | ---: |
| 1 | 10.2396 | 4.9667 |
| 2 | 12.0655 | 5.3964 |
| 3 | 11.6270 | 6.1254 |
| 4 | 12.0967 | 5.7981 |
| Median | 11.8463 | 5.5973 |

Setup medians were 6.5786 s and 1.6558 s. The stream medians were 4.8687 s and 3.9414 s. Each interval has its own median. The follow-up loaded each of the four setup files once during the clock and passed the same tokenizer bytes to state resolution, the fallback backend and native table construction. Both compilers ran during overlapping spans.

All ten launches matched 22,345 packed rows, 91,192,682 token IDs, 100,000 document segments, the full ordered digest and the 88 blocks in the readback section above. The Windows run used in-memory output and ended before metadata generation, Arrow publication and reopening. The Windows publication gate rejected admission, and the optional tokenizer frontend was absent. A separate check simulated frontend availability. The Windows medians show about 53% less time against V3 over this in-memory interval.
