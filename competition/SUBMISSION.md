# Qwen3-4B SFT on H200

## Track

- Track `opt-hf`
- Model `Qwen/Qwen3-4B-Instruct-2507`
- Category `sft-step-time`
- Reference row `qwen3-4b-sft-1gpu`
- Best-use tracks none
- Team lead @saeedamiri
- Planned public fork branch [`submit/opt-hf`](https://github.com/saeedamiri/halo/tree/submit/opt-hf)

## What changed and why

Halo casts selected matrix operands into row and column FP8 layouts in one pass so forward and gradient products can reuse them. The projections return BF16, and full supervised fine-tuning keeps BF16 weights and the stock AdamWBF16 optimizer. The path is opt-in and uses stock BF16 for unsupported shapes.

## Result

On one H200, the rate across paired steady windows rose from **15,588.7 to 17,329.7 tokens/s/GPU**, a stock kit gain of 11.17%. Both sides used the same UltraChat batches, seed 42, 100 updates and three interleaved repeats per point.

| Sequence | Batch | Stock tokens/s/GPU | FP8 candidate tokens/s/GPU |
| --- | ---: | ---: | ---: |
| 1k | 1 | 7,131.5 | 6,930.3 |
| 1k | 16 | 21,299.0 | 25,607.5 |
| 2k | 1 | 13,787.2 | 13,640.8 |
| 2k | 12 | 20,768.9 | 25,012.9 |
| 4k | 1 | 16,730.3 | 17,201.1 |
| 4k | 6 | 19,508.4 | 23,022.8 |
| 8k | 1 | 16,207.3 | 18,461.0 |
| 8k | 3 | 17,170.8 | 19,955.2 |
| 16k | 1 and max | 13,760.8 | 15,343.0 |
| 32k | 1 and max (1) | OOM | OOM |

Both batch-1 slowdowns were within the kit's noise margin. [Stock report](artifacts/qwen3-4b-sft-1gpu/report.txt)

## How to reproduce

```bash
CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64/stubs HALO_QWEN3_SFT_FP8_DUAL=1 python -B scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

The cold candidate took 2.543 minutes on one H200, rounded up. Run the same command on both revisions. [Reproduction and archived evidence](GOLDEN_SOLUTION.md)

## What it builds on

The comparison uses Halo's stock SFT recipe and reference kit, the public Qwen3 checkpoint and UltraChat's `train_sft` split.

## Limits

The result covers steady-window throughput and tolerance-based loss agreement on this row. The stock fit search ended 33m 53s after job start, before the paired measurements. Eligibility under the 30-minute job-start rule is pending.

## Acknowledgment

@saeedamiri read and accepted the rules on 2026-12-02.
