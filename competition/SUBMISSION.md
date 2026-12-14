# Qwen3-4B packed data preparation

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

## Result

Median preparation throughput rose from **3,714.4 to 91,659.0 input rows/s**, a **24.6764×** gain on the whole FineWeb-Edu sample. Three timed launches per side used 16 CPU cores on a single RTX 6000 PRO node with CUDA masked. The four reference checks passed, and the reopened Arrow outputs matched in order. [Official report](artifacts/qwen3-4b-data-processing-cpu16/official-report.txt) · [Paired benchmark log](artifacts/qwen3-4b-data-processing-cpu16/compare-run.log)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Run the command from each clean checkout in the Halo 1.3.0 image with separate empty caches. The stock and optimized commands took about 1.18 and 0.75 minutes, including downloads. [Reproduction and evidence](GOLDEN_SOLUTION.md)

## What it builds on

The benchmark uses Halo's stock reference kit, the public Qwen3 tokenizer and FineWeb-Edu. The manifest declares no additional work under `builds_on`.

## Limits

Training follows the stock BF16 path. Training step time and full-run gain are unmeasured. An empty-cache stock control reproduced the original nine convention failures. After seeding public fixtures, the release source passed Ruff, 772 CPU convention tests and 94 focused CPU data tests in the same pinned Halo image. [Release checks](artifacts/qwen3-4b-data-processing-cpu16/release-checks.md)

## Acknowledgment

@saeedamiri read and accepted the rules on 2026-12-02.
