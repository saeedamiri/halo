# Qwen3 full fine-tuning on one H200

On one H200, a Qwen3-4B supervised fine-tuning sweep went from about **15,589 to 17,330 tokens/s/GPU**. The stock reference kit reported **1.11168×** (+11.17%) across nine paired steady-window measurements. The largest fitting 2k batch gained about 20%, while two small batch-1 cases slowed down within noise and both sides ran out of memory at 32k. At 4k batch 1, the cold candidate processed tokens about 2% faster during the steady window and took about a second longer from command start to finish. These clocks measure different parts of training.

The trainer learns from assistant replies in UltraChat and updates sixteen-bit bfloat16 (BF16) weights with Halo's stock `AdamWBF16` on both revisions. The candidate uses eight-bit floating-point (FP8) math in selected projections. Both revisions saw the same batches. The archived runs passed the kit's loss tolerances with different loss values.

For the short rerun, go to [the pinned setup and commands](#commands-and-evidence-checks). To inspect the result offline, start with [the archived report replay](#replay-the-archived-report).

## How the training path works

One cast writes a BF16 input in FP8 row and column order with the same scale. The forward product and both gradient products use those layouts and return BF16. Halo warms the three products before installing the path. FP8 rounding can change the loss, so the comparison checks it on identical batches. [Cast](../halo/kernels/fp8_dual_cast.py) · [Products](../halo/kernels/fp8_linear.py) · [Installation](../halo/model_loading/qwen3_fp8.py)

`HALO_QWEN3_SFT_FP8_DUAL=1` requests the path on one H200. It requires the pinned runtime, one rank, the pretrained BF16 dense Qwen3 with 36 Liger SwiGLU layers, full fine-tuning, one micro-batch per update and gradient checkpointing off. The three feed-forward projections per layer use FP8 at 4,096 to 65,536 tokens per micro-batch in multiples of 64. Query and attention output projections also use FP8 through 5,760 tokens. Unsupported training shapes use stock BF16 with a warning. A failed warm-up aborts installation.

## Revisions and inputs

| Item | Pin |
| --- | --- |
| Stock Halo 1.3.0 | `d18283633f241412d888c2d9a3c3858698be38bd` |
| Frozen candidate | `ad84ca3182692d1cab06117002dcdc6edae4b8a0` |
| Reference kit tree in both commits | `b151228335262b003a3db31267d78bed8141ef42` |
| Optimizer tree in both commits | `ee5237371a791ef4668654a9ce1fcf297977f79d` |
| Public image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Image manifest (Linux amd64) | `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` |
| Image configuration | `sha256:5f8bfd7aba74e3606611ff37cbcb47f055107e64be7bda6f43e03a5a42d2a9e4` |
| Runtime | Python `3.12`, Halo `1.3.0`, PyTorch `2.11.0+cu130`, PyTorch CUDA `13.0`, `liger-kernel` `0.8.4`, Transformers `5.24.1` |
| Triton distribution metadata | `3.6.0+git5d72932fc5.nv26.3` |
| Imported `triton.__version__` | `3.6.0` |
| Registered device test SHA-256 | `022762560b65816cf7dbc2bbc86e9033967c3dc9896d62e2c48bb38738f9cf31` |
| Model and tokenizer | `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Dataset | `HuggingFaceH4/ultrachat_200k`, `train_sft`, at `8049631c405ae6576f93f445c6b8166f76f5505a` |
| Reference row | `qwen3-4b-sft-1gpu`, kit category `step-time` |

The kit builds exact-length training batches from the pinned input. Both sides use the same recipe, seed and data seed `42`, and 100 updates per launch. The recipe selects `adamw_torch_fused` and Halo resolves it to `AdamWBF16` under BF16. [Row definitions](../scripts/benchmarks/reference/rows.yaml) · [Recipe](../scripts/benchmarks/reference/configs/qwen3-4b-sft-1gpu.yaml) · [Optimizer selection](../halo/trainers/construction/optimizer_selection.py)

## Measured sweep

The stock fit search tried 25 launches to find maximum batches of 16, 12, 6, 3, 1 and 0 as sequence length increased. Batch 1 and the maximum share the same run at 16k. At 32k the kit uses batch 1 for both aliases after finding no fitting batch. The archive retains seven OOM fit probes, six OOM repeats at 32k and both discarded warm-ups.

| Sequence × batch | Stock tokens/s/GPU | Candidate tokens/s/GPU | Raw rate change | Stock score factor |
| --- | ---: | ---: | ---: | ---: |
| 1024 × 1 | 7,131.45 | 6,930.28 | −2.82% | 1.0000 |
| 1024 × 16 | 21,298.97 | 25,607.48 | +20.23% | 1.2023 |
| 2048 × 1 | 13,787.20 | 13,640.83 | −1.06% | 1.0000 |
| 2048 × 12 | 20,768.90 | 25,012.92 | +20.43% | 1.2043 |
| 4096 × 1 | 16,730.29 | 17,201.08 | +2.81% | 1.0281 |
| 4096 × 6 | 19,508.43 | 23,022.79 | +18.01% | 1.1801 |
| 8192 × 1 | 16,207.32 | 18,461.01 | +13.91% | 1.1391 |
| 8192 × 3 | 17,170.81 | 19,955.16 | +16.22% | 1.1622 |
| 16384 × 1 (both entries) | 13,760.77 | 15,342.97 | +11.50% | 1.1150 |
| 32768 × 1 (both entries) | OOM | OOM | | |

The kit computes tokens per second from steps 6–100 and takes the median of three repeats on each side. Its raw geometric rate ratio was 1.10684×. For the scored ratio, the kit sets points within their noise margin to 1.0, then takes the geometric mean across the nine fitting points. Seven points were outside noise. The reported rate ratio measures this benchmark's steady training window. End-to-end fine-tune duration was outside the measurement.

The paired recordings agree on the training data, batch digests and order. The finite-loss, first-step loss, per-step loss-band and mean-loss checks passed at each fitting point. The largest absolute mean-loss difference was +0.2703% at 4096 × 1, within the kit's 0.5% allowance there. The separate optimizer update diagnostic also passed. All four registered device checks passed on the H200. Seven completed candidate launches used the documented BF16 fallback, three used 180 FP8 projections and 18 used 108. Peak allocated memory went from 41.1 to 43.6 GiB at 4096 × 1 and from 134.2 to 126.5 GiB at 4096 × 6. These results cover the pinned recipe, device and 100-update horizon. Parameter equality, downstream quality and other GPU types were unmeasured.

## Cold commands and time limits

The archived job ran the stock `measure` command once on each revision at 4096 × 1, in separate detached checkouts and empty scratch and cache roots. Its wrapper used unbuffered Python, an explicit `--root` for each side and a timeout. The command in the manifest uses the same scripts and settings, with the scratch root provided through the stock environment. The two cold runs matched batch digests. The cold candidate activated 180 projections.

| Cold measurement | Stock | Candidate |
| --- | ---: | ---: |
| Command wall time, seconds | 151.462 | 152.525 |
| Time to first step, seconds | 38.749 | 40.806 |
| Time to steady window, seconds | 39.761 | 41.855 |
| Steady-window tokens/s/GPU | 16,890.54 | 17,242.92 |
| Peak allocated GPU GiB | 41.146 | 43.583 |
| Peak reserved GPU GiB | 41.199 | 44.365 |

The cold pair took 303.987 seconds including downloads and data preparation inside the commands. Charging one additional cold-equivalent launch per side gives 607.974 seconds, about 10 minutes for four commands. This estimate covers the judges' short rerun budget on comparable hardware and excludes image pull, scheduling and checkout. A separate timed cached pair and an end-to-end rerun from this guide remain pending.

The full stock sweep took 7,722.9 seconds. Its fit search ended 2,032.969 seconds (33m 53s) after job start, before any scored pairs. The separate 30-minute job-start rule for the measured effect therefore remains unresolved for this result. The manifest is prepared for local review with `final_review: false`. [Submission](SUBMISSION.md)

## Replay the archived report

The [archive inventory](artifacts/qwen3-4b-sft-1gpu/README.md) lists the report, all launches and fit outcomes, benchmark recordings, canonical data hashes, device checks and both cold runs. The archived report stays byte-for-byte identical after masking the temporary guest root in the raw logs and launch directory fields. The [manifest](submission.yaml) holds its unedited `result:` block.

From the clone root, verify the checksums and regenerate the stock report on Linux with Python 3.12 and the reference kit's dependencies. These commands use the archived files and need no GPU, model download or private receipts.

```sh
set -eu
evidence=competition/artifacts/qwen3-4b-sft-1gpu
(cd "$evidence" && sha256sum --strict -c SHA256SUMS)
report=$(mktemp)
trap 'rm -f -- "$report"' EXIT
python -B scripts/benchmarks/reference/compare.py report "$evidence/reference" > "$report"
cmp "$evidence/report.txt" "$report"
```

## Collect evidence from a rerun

1. Run the in-image source and device checks on the clean checkout with this guide and the configuration catalogue. The two cold measurements and the full comparison use separate checkouts at the exact revisions above. Keep the report's recorded candidate SHA when adding documentation, manifest fields and evidence to the hand-in commit. Measure again if the training source changes.
2. Measure the stock and candidate cold at sequence length 4,096, batch 1. Then time a cached launch per side. The two cold clocks plus the two cached clocks must leave headroom in the **one 30-minute rerun budget** for setup and any additional launches. Use the verified cold candidate duration for `run.minutes`.
3. Run all twelve row entries with three repeats per side. The pinned kit must produce a passing report. The evidence check verifies log coverage and compares the entire saved report with a fresh `report` from the frozen checkout. Copy its `result:` block unchanged, including slowdowns and fit outcomes as printed.

Keep the run directory, allocation start and end times, image identity, revision record, phase clocks and console logs. Save the device log and the cold and cached `measure.json`, `recording.json`, `launch.json`, `config.yaml` and `launch.log`. For the full row keep `result.json`, the official report, both run-wide warm-ups, every fit probe and measured repeat and any out-of-memory logs. Keep partial evidence from a failed phase.

Use the [commands below](#commands-and-evidence-checks) and the [manifest instructions](#fill-the-manifest-from-the-verified-packet).

## Commands and evidence checks

<details>
<summary>Show the Bash commands and evidence checker</summary>

### Prepare the checkouts

Use Bash on an idle x86-64 Linux node with one H200 at GPU index `0`, a working NVIDIA Docker runtime, Git, Python 3.12 and `whitehalo` 1.3.0. Start at the root of a clean regular clone with LF line endings that contains this committed guide, the configuration catalogue entry and both pinned commits. Set `HALO_SCRATCH` to an existing writable directory outside the clone. The public image contains the training dependencies. The model and dataset download from the public Hub. [Host launcher](../human-docs/whitehalo.md)

Before starting, check `df -h "$HALO_SCRATCH"` for room for two checkouts, three model and data caches, and the logs. Check `free -h` for available host RAM and `nvidia-smi --id=0` for GPU health and other processes. Check free space on the Docker data disk. Pulls and launches use the manifest digest from the pins table.

Run the checkout, source check, timing, sweep and evidence blocks in the same Bash shell and allocation. Keep the printed run directory even if a later command fails.

```bash
set -euo pipefail
base=d18283633f241412d888c2d9a3c3858698be38bd
candidate=ad84ca3182692d1cab06117002dcdc6edae4b8a0
kit_tree=b151228335262b003a3db31267d78bed8141ef42
optimizer_tree=ee5237371a791ef4668654a9ce1fcf297977f79d
image=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
image_config=sha256:5f8bfd7aba74e3606611ff37cbcb47f055107e64be7bda6f43e03a5a42d2a9e4
row=qwen3-4b-sft-1gpu
kit=scripts/benchmarks/reference/compare.py
source_repo=$(pwd -P)
scratch=$(cd "${HALO_SCRATCH:?set a scratch directory outside the clone}" && pwd -P)
case "$scratch/" in "$source_repo/"*) echo 'Use scratch outside the clone.' >&2; exit 1 ;; esac
test -d .git
test -z "$(git status --porcelain --untracked-files=all)"
hand_in=$(git rev-parse HEAD)
git merge-base --is-ancestor "$candidate" "$hand_in"
git cat-file -e "$hand_in:competition/GOLDEN_SOLUTION.md"
git grep -Fq HALO_QWEN3_SFT_FP8_DUAL "$hand_in" -- agent-docs/reference/configuration-reference.md
git diff --exit-code "$candidate" "$hand_in" -- . \
  ':(exclude)agent-docs/reference/configuration-reference.md' \
  ':(exclude)competition/GOLDEN_SOLUTION.md' ':(exclude)competition/SUBMISSION.md' \
  ':(exclude)competition/submission.yaml' ':(exclude)competition/artifacts/**'
test "$(git rev-list --parents -n 1 "$candidate")" = "$candidate $base"
for revision in "$base" "$candidate"; do
  test "$(git rev-parse "$revision:scripts/benchmarks/reference")" = "$kit_tree"
  test "$(git rev-parse "$revision:halo/optimizers")" = "$optimizer_tree"
done
work=$(mktemp -d "$scratch/qwen3-fp8.XXXXXX")
printf 'Run directory %s\n' "$work"
printf 'stock=%s\ncandidate=%s\nhand_in=%s\n' "$base" "$candidate" "$hand_in" > "$work/revisions.txt"
git clone --quiet --no-hardlinks --no-checkout "$source_repo" "$work/stock"
git clone --quiet --no-hardlinks --no-checkout "$source_repo" "$work/candidate"
git -C "$work/stock" switch --quiet --detach "$base"
git -C "$work/candidate" switch --quiet --detach "$candidate"
for checkout in stock candidate; do
  test -z "$(git -C "$work/$checkout" status --porcelain --untracked-files=all)"
done
docker pull --platform linux/amd64 "$image"
docker image inspect --format '{{.Os}}/{{.Architecture}} {{.Id}}{{range .RepoDigests}}{{println}}{{.}}{{end}}' \
  "$image" | tee "$work/image.txt"
grep -Fxq "linux/amd64 $image_config" "$work/image.txt"
grep -Fxq "$image" "$work/image.txt"

run_image() (
  cd "$1" || exit
  run_scratch=$2
  shift 2
  mkdir -p "$run_scratch" || exit
  whitehalo shell --engine docker --image "$image" --gpus 0 --repo "$PWD" \
    --scratch "$run_scratch" --env-file none --aws none \
    --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory \
    --env GIT_CONFIG_VALUE_0=/workspace --env HALO_QWEN3_SFT_FP8_DUAL=1 \
    --env HF_HUB_DISABLE_IMPLICIT_TOKEN=1 --env "REF_ROOT=$run_scratch/reference" \
    --env "XDG_CACHE_HOME=$run_scratch/cache" --env "TRITON_CACHE_DIR=$run_scratch/triton" \
    --env "CUDA_CACHE_PATH=$run_scratch/cuda" --env "TORCHINDUCTOR_CACHE_DIR=$run_scratch/inductor" \
    -- bash -euc '
      test "$HALO_QWEN3_SFT_FP8_DUAL" = 1
      printf "HALO_QWEN3_SFT_FP8_DUAL=%s\n" "$HALO_QWEN3_SFT_FP8_DUAL"
      export CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64/stubs
      exec "$@"
    ' bash "$@"
)

clock_stamp() {
  python3.12 -E -c '
from datetime import UTC, datetime
from time import monotonic_ns

before = monotonic_ns()
utc = datetime.now(UTC)
after = monotonic_ns()
print(f"{utc:%Y-%m-%dT%H:%M:%S.%fZ} {before} {after}")
'
}

capture() {
  local name=$1 start end start_utc start_before start_after end_utc end_before end_after status=0
  shift
  start=$(clock_stamp) || return
  read -r start_utc start_before start_after <<< "$start" || return
  printf 'started_utc=%s\nstarted_monotonic_ns=%s,%s\n' \
    "$start_utc" "$start_before" "$start_after" > "$work/$name.clock" || return
  "$@" 2>&1 | tee "$work/$name.log" || status=$?
  end=$(clock_stamp) || return
  read -r end_utc end_before end_after <<< "$end" || return
  printf 'ended_utc=%s\nended_monotonic_ns=%s,%s\nelapsed_s=%s\nexit=%s\n' \
    "$end_utc" "$end_before" "$end_after" \
    "$(((end_after - start_before + 999999999) / 1000000000))" "$status" >> "$work/$name.clock" || return
  return "$status"
}
```

### Check the hand-in source and GPU

This step checks the hand-in commit inside the pinned public image. The runtime probe checks installed Triton distribution metadata and the imported module version independently. PyTorch CUDA is the CUDA release used to build PyTorch. The probe also exercises a BF16 operation on the one visible H200. The registered device test runs under `torchrun` with one rank. Timing starts only after Ruff, both CPU test invocations and all four device checks pass, and the device launcher exits zero.

The host launcher uses the image's original entrypoint and keeps its Triton and CUDA runtime paths. It sets `CPATH` to the toolkit headers and `LIBRARY_PATH` to the link-time driver stubs for every phase. If Triton reports a missing `cuda.h`, check that the entrypoint runs and that the child process inherits these compiler paths. An empty environment can drop them. Rerun the device check before timing.

```bash
capture preflight run_image "$source_repo" "$work/preflight" bash -euc '
  test "$(git rev-parse HEAD)" = "$1"
  test -z "$(git status --porcelain --untracked-files=all)"
  printf "HAND_IN_COMMIT=%s\n" "$1"
  export PYTHONDONTWRITEBYTECODE=1
  ruff check --no-cache .
  printf "CHECK: Ruff passed\n"
  pytest -p no:cacheprovider -m cpu tests/cpu/conventions
  printf "CHECK: CPU conventions passed\n"
  pytest -p no:cacheprovider -m cpu tests/cpu/model_loading/test_qwen3_fp8_sft.py
  printf "CHECK: Qwen3 FP8 CPU tests passed\n"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  python -IB - <<"PY"
import json
import re
import subprocess
import sys
from importlib.metadata import version

import torch
import transformers
import triton

expected = {
    "python": [3, 12],
    "halo_dist": "1.3.0",
    "torch": "2.11.0+cu130",
    "torch_cuda": "13.0",
    "triton_dist": "3.6.0+git5d72932fc5.nv26.3",
    "triton_import": "3.6.0",
    "liger_dist": "0.8.4",
    "transformers": "5.24.1",
}
observed = {
    "python": list(sys.version_info[:2]),
    "halo_dist": version("halo"),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "triton_dist": version("triton"),
    "triton_import": getattr(triton, "__version__", None),
    "liger_dist": version("liger-kernel"),
    "transformers": transformers.__version__,
}
print("RUNTIME " + json.dumps(observed, sort_keys=True), flush=True)
assert observed == expected, "Installed runtime differs from the pins"
gpu, = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,compute_cap", "--format=csv,noheader,nounits"],
    text=True, timeout=15,
).strip().splitlines()
name, total, used, capability = (field.strip() for field in gpu.split(","))
assert re.fullmatch(r"(?:NVIDIA )?H200(?: NVL)?", name) and capability == "9.0", "Expected a physical H200"
assert int(total) >= 135_000 and 0 <= int(used) < 1024, "Expected an idle full-memory H200"
assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one visible CUDA device"
assert "H200" in torch.cuda.get_device_name(0).split(), "Expected an H200"
assert torch.cuda.get_device_capability(0) == (9, 0), "Expected SM90"
assert torch.cuda.mem_get_info(0)[0] >= 100 * 1024**3, "Expected at least 100 GiB free GPU memory"
assert torch.cuda.is_bf16_supported(), "Expected CUDA BF16 support"
assert torch.ones((), device="cuda", dtype=torch.bfloat16).add_(1).item() == 2, "CUDA BF16 probe failed"
PY
  printf "CHECK: pinned runtime passed\n"
  device_test=tests/gpu/kernels/test_qwen3_fp8_linear.py
  device_sha=022762560b65816cf7dbc2bbc86e9033967c3dc9896d62e2c48bb38738f9cf31
  printf "%s  %s\n" "$device_sha" "$device_test" | sha256sum --check
  device_log="$HALO_DATA_ROOT/device-check.log"
  device_exit=0
  timeout --kill-after=5s 155s python -B -u -m torch.distributed.run --nproc_per_node=1 \
    --max_restarts=0 --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 "$device_test" \
    > "$device_log" 2>&1 || device_exit=$?
  cat "$device_log"
  printf "DEVICE_EXIT=%s\n" "$device_exit"
  test "$device_exit" = 0
  python -IB - "$device_log" <<"PY"
import json
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
assert "SKIP:" not in text, "Device check skipped"
prefix = "__HALO_TEST_RESULT__ "
results = [json.loads(line[len(prefix):]) for line in text.splitlines() if line.startswith(prefix)]
checks = dict.fromkeys(("cast_layouts", "nonfinite_cast_layouts", "nonfinite_products", "sft_projections"), True)
assert results == [{"status": "pass", "checks": checks, "metrics": {}}], "Expected all four device checks"
assert all(value is True for value in results[0]["checks"].values()), "Invalid device check result"
PY
  printf "CHECK: Qwen3 FP8 device checks passed\n"
  test "$(git rev-parse HEAD)" = "$1"
  test -z "$(git status --porcelain --untracked-files=all)"
' bash "$hand_in"
grep -Fxq 'CHECK: Qwen3 FP8 device checks passed' "$work/preflight.log"
```

### Reproduce one point with empty and warm caches

Use this in-image command for `run.command`. The host block below runs it from each pinned checkout. The stock revision ignores the flag. `measure` trains 100 updates at sequence length `4096`, batch `1`, and emits one `REFERENCE_RESULT` line. The candidate should log 180 FP8 projections at this shape.

```bash
CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64/stubs HALO_QWEN3_SFT_FP8_DUAL=1 \
  python -B scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

Each cold launch starts with empty model, data and kernel caches. Its clock includes container startup, downloads and data build. Each cached launch uses its side's existing scratch with a separate output directory. In the budget estimate the cold launches cover one warm-up per side, and the cached launches cover one timed rerun per side. Subtract the time for setup and any further launches from the printed headroom, using each side's cached clock for its extra launches. Leave reproduction pending if that estimate exhausts the budget.

```bash
for side in stock candidate; do
  run_scratch="$work/cold-$side"
  test ! -e "$run_scratch"
  if capture "cold-$side" run_image "$work/$side" "$run_scratch" \
    python -B "$kit" measure "$row" --point 4096x1; then
    capture "warm-$side" run_image "$work/$side" "$run_scratch" \
      python -B "$kit" measure "$row" --point 4096x1 \
      --out "$run_scratch/reference/warm-measure/$row/4096x1" ||
      printf 'Cached %s launch failed. See warm-%s.log.\n' "$side" "$side" >&2
  else
    printf 'Cold %s launch failed. See cold-%s.log.\n' "$side" "$side" >&2
  fi
done
```

### Compare the full row

The kit builds the comparison data from the stock revision and launches both revisions with the flag set. It resolves twelve entries at lengths `1024`, `2048`, `4096`, `8192`, `16384` and `32768`, each at batch `1` and the largest batch the stock probes find within the row's limits. Both entries share one measured point if the probes find that at most batch `1` fits. After the probes, the kit discards one warm-up per side at `1024x1` before the first measured launch. It interleaves three measured repeats per side at each distinct point. [Reference protocol](../agent-docs/optimization/reference-benchmarks.md)

```bash
sweep_status=0
capture sweep run_image "$work/candidate" "$work/sweep" bash -euo pipefail -c '
  kit=scripts/benchmarks/reference/compare.py
  out="$HALO_DATA_ROOT/results"
  run_status=0
  python -B "$kit" run qwen3-4b-sft-1gpu --base "$1" --points all --repeats 3 \
    --root "$REF_ROOT" --out "$out" || run_status=$?
  if test -f "$out/result.json"; then
    python -B "$kit" report "$out" | tee "$HALO_DATA_ROOT/official-report.txt"
  fi
  exit "$run_status"
' bash "$base" || sweep_status=$?
printf 'Full comparison exit %s\n' "$sweep_status"
```

### Check the evidence

Regenerate the report inside the image from the frozen candidate and the retained `result.json`. The host check compares the entire report byte for byte and checks the image identity, source preflight, clocks, full sweep and batch digests. Keep the `RUNTIME` line in `preflight.log` and the structured device result in both `preflight.log` and `preflight/device-check.log`. At batch `1`, expect BF16 at `1024` and `2048`, 180 FP8 projections at `4096` and 108 at longer lengths that fit. A BF16 fallback warning on a selected shape invalidates its FP8 coverage even when loss passes.

Each phase clock records UTC to the microsecond, with a reading of the monotonic clock before and after each UTC reading. The checker requires both clocks to agree within that sampling interval and timestamp precision. It counts the larger duration, rounded up to whole seconds. If a clock is missing or disagrees, repeat the timed procedure on a host with a stable clock.

```bash
capture report-check run_image "$work/candidate" "$work/sweep" bash -euc '
  test "$(git rev-parse HEAD)" = "$1"
  test -z "$(git status --porcelain --untracked-files=all)"
  report="$HALO_DATA_ROOT/regenerated-report.txt"
  python -B scripts/benchmarks/reference/compare.py report "$HALO_DATA_ROOT/results" \
    > "$report" || { status=$?; cat "$report"; exit "$status"; }
' bash "$candidate"

python3.12 -E - "$work" "$base" "$candidate" "$row" "$hand_in" "$image" "$image_config" <<'PY'
import json
import math
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

work, base, candidate, row, hand_in, image, image_config = sys.argv[1:]
work = Path(work)
results = work / 'sweep' / 'results'
activation = re.compile(r'Enabled dual-layout FP8 compute on (\d+) Qwen3 SFT projections at (\d+) tokens per micro-batch')
oom = re.compile(
    r'out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|_STATUS_ALLOC_FAILED',
    re.IGNORECASE,
)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_clock(name):
    clock = {}
    try:
        for line in (work / f'{name}.clock').read_text(encoding='ascii').splitlines():
            field, sep, value = line.partition('=')
            assert sep and field not in clock, f'{name}: malformed or duplicate clock field {field!r}'
            clock[field] = value
    except (OSError, UnicodeError) as error:
        raise AssertionError(f'{name}: cannot read phase clock') from error
    assert clock.keys() == {
        'started_utc', 'ended_utc', 'started_monotonic_ns', 'ended_monotonic_ns', 'elapsed_s', 'exit',
    }, f'{name}: missing or unexpected clock fields'
    assert clock['exit'] == '0', f'{name}: launch exit {clock["exit"]}'

    utc = []
    monotonic = []
    for boundary in ('started', 'ended'):
        timestamp = clock[f'{boundary}_utc']
        ticks = clock[f'{boundary}_monotonic_ns']
        assert re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z', timestamp), (
            f'{name}: {boundary} UTC must have six fractional digits and a Z suffix'
        )
        try:
            utc.append(datetime.fromisoformat(timestamp))
        except ValueError as error:
            raise AssertionError(f'{name}: invalid {boundary} UTC') from error
        assert re.fullmatch(r'[0-9]{1,19},[0-9]{1,19}', ticks), f'{name}: invalid {boundary} monotonic readings'
        monotonic.extend(map(int, ticks.split(',')))

    start_before, start_after, end_before, end_after = monotonic
    assert 0 < start_before <= start_after < end_before <= end_after, f'{name}: unordered monotonic readings'
    utc_ns = ((utc[1] - utc[0]) // timedelta(microseconds=1)) * 1000
    lower_ns = end_before - start_after
    upper_ns = end_after - start_before
    assert utc_ns > 0 and lower_ns - 1000 < utc_ns < upper_ns + 1000, f'{name}: UTC and monotonic clocks disagree'
    second_ns = 10**9
    assert clock['elapsed_s'] == str((upper_ns + second_ns - 1) // second_ns), f'{name}: elapsed_s disagrees'
    seconds = (max(upper_ns, utc_ns) + second_ns - 1) // second_ns
    return seconds, (utc[0], start_before), (utc[1], end_after)


def console(name):
    log = (work / f'{name}.log').read_text(encoding='utf-8', errors='replace').splitlines()
    assert 'HALO_QWEN3_SFT_FP8_DUAL=1' in log, name
    return log


def check_record(lines, tag, expected, source):
    def unique_fields(items):
        fields = {}
        for key, value in items:
            assert key not in fields, f'{source}: duplicate {tag} field {key!r}'
            fields[key] = value
        return fields

    prefix = f'{tag} '
    records = [line for line in lines if line == tag or line.startswith(prefix)]
    assert len(records) == 1, f'{source}: expected one {tag} record'
    try:
        record = json.loads(records[0].removeprefix(prefix), object_pairs_hook=unique_fields)
    except ValueError as error:
        raise AssertionError(f'{source}: malformed {tag} record') from error
    assert json.dumps(record, sort_keys=True) == json.dumps(expected, sort_keys=True), (
        f'{source}: {tag} record differs from the expected fields and values'
    )


def check_log(directory, revision, tokens):
    path = directory / 'launch.log'
    log = path.read_text(encoding='utf-8', errors='replace')
    enabled = activation.findall(log)
    warnings = [line for line in log.splitlines() if 'Qwen3 FP8' in line and 'using' in line]
    if revision == base:
        assert not enabled and not warnings, path
    elif 4096 <= tokens <= 65536 and tokens % 64 == 0:
        assert enabled == [(str(180 if tokens <= 5760 else 108), str(tokens))], path
        assert not warnings, path
    else:
        assert not enabled and any(f'unsupported micro-batch of {tokens} tokens' in line for line in warnings), path


def check_training(directory, revision, tokens, *, exported=False):
    record = load(directory / 'recording.json')
    assert record['halo_commit'] == (None if exported else revision), directory
    assert record['world_size'] == record['data_parallel_size'] == 1, directory
    assert record['num_steps'] == len(record['losses']) == 100, directory
    assert all(map(math.isfinite, record['losses'])), directory
    assert 'H200' in record['gpu_name'].split(), directory
    check_log(directory, revision, tokens)


def launch_outcome(directory):
    outcome = load(directory / 'launch.json')['outcome']
    log = directory / 'launch.log'
    assert outcome in ('fits', 'does not fit') and log.is_file(), directory
    if outcome == 'does not fit':
        assert oom.search(log.read_text(encoding='utf-8', errors='replace')), f'{log}: missing GPU OOM evidence'
    return outcome


clocks = {}
previous_end = None
for name in ('preflight', 'cold-stock', 'warm-stock', 'cold-candidate', 'warm-candidate', 'sweep', 'report-check'):
    clocks[name], started, ended = read_clock(name)
    if previous_end is not None:
        assert all(start >= end for start, end in zip(started, previous_end)), f'{name}: phase clocks overlap or are out of order'
    previous_end = ended

preflight = console('preflight')
for marker in (
    f'HAND_IN_COMMIT={hand_in}', 'CHECK: Ruff passed', 'CHECK: CPU conventions passed',
    'CHECK: Qwen3 FP8 CPU tests passed', 'CHECK: pinned runtime passed',
    'CHECK: Qwen3 FP8 device checks passed',
):
    assert marker in preflight, marker
check_record(preflight, 'RUNTIME', {
    'python': [3, 12], 'halo_dist': '1.3.0', 'torch': '2.11.0+cu130', 'torch_cuda': '13.0',
    'triton_dist': '3.6.0+git5d72932fc5.nv26.3', 'triton_import': '3.6.0',
    'liger_dist': '0.8.4', 'transformers': '5.24.1',
}, 'preflight.log')
assert [line for line in preflight if line.startswith('DEVICE_EXIT=')] == ['DEVICE_EXIT=0'], (
    'preflight.log: expected one DEVICE_EXIT=0 record'
)
device_path = work / 'preflight' / 'device-check.log'
assert device_path.is_file(), f'{device_path}: missing device log'
device = device_path.read_text(encoding='utf-8', errors='replace').splitlines()
device_exit_line = preflight.index('DEVICE_EXIT=0')
assert device and preflight[device_exit_line - len(device):device_exit_line] == device, (
    'preflight.log: retained device log differs from the output before DEVICE_EXIT=0'
)
assert not any('SKIP:' in line for line in device), f'{device_path}: device check skipped'
checks = dict.fromkeys(('cast_layouts', 'nonfinite_cast_layouts', 'nonfinite_products', 'sft_projections'), True)
device_pass = {'status': 'pass', 'checks': checks, 'metrics': {}}
check_record(device, '__HALO_TEST_RESULT__', device_pass, 'device-check.log')
check_record(preflight, '__HALO_TEST_RESULT__', device_pass, 'preflight.log device output')
image_record = (work / 'image.txt').read_text(encoding='ascii').splitlines()
assert image_record and image_record[0] == f'linux/amd64 {image_config}', 'Image configuration differs'
assert image in image_record[1:], 'Image manifest differs'

cold_seconds = clocks['cold-stock'] + clocks['cold-candidate']
assert cold_seconds < 1800, f'The cold pair alone used {cold_seconds}s of the shared 1800s budget'
warm_seconds = clocks['warm-stock'] + clocks['warm-candidate']
headroom = 1800 - cold_seconds - warm_seconds
assert headroom > 0, f'Cold pair {cold_seconds}s plus cached pair {warm_seconds}s leaves no rerun headroom'

witnesses = []
for side, revision in [('stock', base), ('candidate', candidate)]:
    for kind, subdir in [('cold', 'measure'), ('warm', 'warm-measure')]:
        name = f'{kind}-{side}'
        directory = work / f'cold-{side}' / 'reference' / subdir / row / '4096x1'
        assert launch_outcome(directory) == 'fits', directory
        check_training(directory, revision, 4096)
        witness = load(directory / 'measure.json')
        prefix = 'REFERENCE_RESULT '
        lines = console(name)
        assert [json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)] == [witness], name
        assert witness['row'] == row and witness['point'] == '4096x1' and witness['last_step'] == 100, name
        witnesses.append(witness)
for field in ('batch_digests_sha256', 'data_sha256', 'kit'):
    assert witnesses[0][field] and all(w[field] == witnesses[0][field] for w in witnesses), field

console('sweep')
result = load(results / 'result.json')
assert (result['row'], result['base_commit'], result['head_commit']) == (row, base, candidate)
assert result['world_size'] == 1 and 'H200' in result['gpu_name'].split()
assert not (result['head']['modified'] or result['head_changed_during_run'] or result['kit_modified'])
assert {path: hashes['base'] for path, hashes in result['kit'].items()} == witnesses[0]['kit']
assert result['repeats'] == 3 and result['steps'] == 100 and result['seed'] == 42
assert result['warm_up'] == 'run', result['warm_up']
lengths = (1024, 2048, 4096, 8192, 16384, 32768)
assert set(result['data_sha256']) == {str(n) for n in lengths}
assert witnesses[0]['data_sha256']['4096'] == result['data_sha256']['4096']
entries = result['row_points']
resolved = {entry['key']: entry['measured'] for entry in entries}
assert len(entries) == 12 and set(resolved) == {f'{n}x{b}' for n in lengths for b in (1, 'max')}
assert result['points_complete'] and not (result['points_missing'] or result['points_outside_row'])
assert len(result['points']) == len(set(resolved.values()))
assert set(resolved.values()) == {point['key'] for point in result['points']}
assert len(result['max_batch']) == len(lengths) and {search['seq'] for search in result['max_batch']} == set(lengths)
for search in result['max_batch']:
    seq = search['seq']
    assert search['probes'] and search['probes'][0]['batch'] == 1, search
    fitting = []
    for probe in search['probes']:
        batch = probe['batch']
        tokens = seq * batch
        directory = results / 'max-batch' / f'{seq}x{batch}'
        assert batch >= 1 and tokens <= search['max_batch_tokens'] == 65536, directory
        outcome = launch_outcome(directory)
        assert outcome == probe['outcome'], directory
        if outcome == 'fits':
            check_training(directory, base, tokens, exported=True)
            fitting.append(batch)
    assert search['found'] == max(fitting, default=0), search
    assert resolved[f'{seq}x1'] == f'{seq}x1', search
    assert resolved[f'{seq}xmax'] == f"{seq}x{max(1, search['found'])}", search

sides = [('base', base), ('head', candidate)]
for side, revision in sides:
    directory = results / '1024x1' / f'warm-up-{side}'
    if launch_outcome(directory) == 'fits':
        check_training(directory, revision, 1024, exported=(side == 'base'))
for point in result['points']:
    key = point['key']
    sequence, batch = map(int, key.split('x'))
    assert not point['fit_problems'], (key, point['fit_problems'])
    for side, revision in sides:
        for repeat in range(1, 4):
            directory = results / key / f'{side}-{repeat}'
            outcome = launch_outcome(directory)
            assert (outcome == 'fits') == point[f'{side}_fits'], directory
            if outcome == 'fits':
                check_training(directory, revision, sequence * batch, exported=(side == 'base'))
    if point['base_fits'] and point['head_fits']:
        for check in ('batch_digests', 'finite_loss', 'step1_loss', 'loss_band', 'loss_mean'):
            assert point['checks'][check]['pass'], (key, check)
assert result['verdict']['pass'] and not result['verdict']['failed'], result['verdict']
console('report-check')
report = (work / 'sweep' / 'official-report.txt').read_bytes()
regenerated = (work / 'sweep' / 'regenerated-report.txt').read_bytes()
assert report == regenerated, 'The saved official report differs from the regenerated report'
assert b'result:' in regenerated.splitlines(), 'The pinned report produced no result block'
print('Source checks, reproductions, full row coverage, FP8 activation, loss and report match passed.')
print(f'Cold pair {cold_seconds}s + cached pair {warm_seconds}s; rerun headroom {headroom}s.')
print(f'Cold candidate {clocks["cold-candidate"]}s. Cached stock {clocks["warm-stock"]}s, candidate {clocks["warm-candidate"]}s.')
PY
```

</details>

## Fill the manifest from the verified packet

Use `competition/artifacts/` for the committed evidence and list it in `artifacts`. Git ignores `*.log`, so stage each log with `git add -f <path>` and verify the paths with `git diff --cached --name-only`.

- Copy the `result:` block from `sweep/official-report.txt` unchanged. Use its steady-window tokens per second per GPU and keep every reported point. The loss checks cover this recipe's 100 updates. Downstream quality needs its own measurement.
- Use the in-image command above for `run.command`. Use `1` for `run.gpus`, `H200` for `run.hardware` and `scripts/benchmarks/reference/configs/qwen3-4b-sft-1gpu.yaml` for `run.config`. For `run.minutes`, divide the cold candidate seconds printed by the evidence checker by 60.
- Use `sft-step-time` for `optimization.category`, `HuggingFaceH4/ultrachat_200k` for `optimization.dataset` and `train_sft` for `optimization.subset`. In `optimization.dataset_reason`, give the need for assistant turns for completion-only loss. Use the model ID and row ID in the pins table for `extra.model` and `extra.reference_row`.

Follow the README for the remaining fields and submission steps. [Measuring an optimization](../README.md#measuring-an-optimization)
