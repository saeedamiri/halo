# Qwen3-4B packed data preparation and opt-in SFT

| | |
| --- | --- |
| Track | `opt-hf` |
| Model | `Qwen/Qwen3-4B-Instruct-2507` |
| Category | `data-processing` |
| Reference row | `qwen3-4b-data-processing-cpu16` |
| Team lead | @saeedamiri |
| Best-use tracks | None |
| Final branch | [`submit/opt-hf`](https://github.com/saeedamiri/halo/tree/submit/opt-hf) |
| Writeup | [Hugging Face Space](https://huggingface.co/spaces/Saeied/halo-qwen) |

## What changed

The preparation path verifies the Qwen3 tokenizer and streams local Parquet text to native tokenization and packing workers. It writes packed Arrow batches in source group order. Inputs outside native coverage use the standard path.

An opt-in H200 training path uses FP8 matrix products for selected SFT projections and keeps BF16 weights and optimizer moments. [Training path and measurements](GOLDEN_SOLUTION.md#how-the-training-path-works)

## Result

Median preparation throughput rose from **3,714.4 to 91,659.0 input rows/s**, a **24.6764×** gain on the whole FineWeb-Edu sample. Three timed launches per side used 16 CPU cores on a single RTX 6000 PRO node with CUDA masked. The four reference checks passed, and the reopened Arrow outputs matched in order. [Official report](artifacts/qwen3-4b-data-processing-cpu16/official-report.txt) · [Paired benchmark log](artifacts/qwen3-4b-data-processing-cpu16/compare-run.log)

On one H200, the full reference grid measured 11.45% higher steady SFT throughput for the combined source. The kit ran three repeats per side. Nine shapes fit both revisions. Both ran out of memory at 32k. In the same job, a separate cold pair at `4096x1` published after 260.575 seconds. The full grid took 7,248.9 seconds. [Stock SFT report](artifacts/qwen3-4b-sft-combined/report.txt) · [Cold timings](artifacts/qwen3-4b-sft-combined/README.md#early-cold-pair)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Run the command from each clean checkout in the Halo 1.3.0 image with separate empty caches. The cold timings include public downloads. [Reproduction and evidence](GOLDEN_SOLUTION.md)

## Release checks

With public fixtures seeded, the combined source passed Ruff, 772 CPU convention tests with 4,224 subtests, and 115 CPU tests covering the touched modules, including FP8. No tests were skipped. The four registered GPU assertions passed in both combined H200 jobs. [Combined release checks and commands](GOLDEN_SOLUTION.md#combined-release-checks)

## What it builds on

The benchmark uses Halo's stock reference kit, the public Qwen3 tokenizer and FineWeb-Edu. The manifest declares no additional work under `builds_on`.

## Limits

The principal result covers CPU preparation. The supplementary H200 grid measures steady training steps. Full training duration is unmeasured. [Earlier one-shape diagnostic](artifacts/qwen3-4b-sft-4096x1-diagnostic/README.md) · [Historical FP8-only grid](GOLDEN_SOLUTION.md#replay-the-archived-report) · [CPU release checks](artifacts/qwen3-4b-data-processing-cpu16/release-checks.md)

## Acknowledgment

@saeedamiri read and accepted the rules on 2026-12-02.
