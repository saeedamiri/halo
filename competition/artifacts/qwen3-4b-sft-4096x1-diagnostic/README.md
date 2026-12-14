# Qwen3-4B on one H200 at 4,096 tokens

One job ran the stock SFT recipe at batch one with independent caches for stock and combined source. Each checkout ran once from empty caches and once with its own caches reused. The first comparable pair finished 406.975 seconds after job start, and all four commands finished after 462.073 seconds. Both clocks are within 30 minutes. The job finished after 464.955 seconds of runtime.

| Cache | Stock wall (s) | Combined wall (s) | Wall change | Stock steady tokens/s/GPU | Combined steady tokens/s/GPU | Steady change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 155.204 | 171.436 | 10.46% slower | 16,708.86 | 17,208.44 | +2.99% |
| Cached | 55.234 | 55.084 | 0.27% faster | 16,783.29 | 17,415.09 | +3.76% |

Steady throughput uses steps 6–100. Wall time includes data preparation, model loading and warm-up. These are single observations for each cache mode.

Stock was `d18283633f241412d888c2d9a3c3858698be38bd`. The measured combined revision was `7c979ce2d04f46db8ab34073249c795dbe9e549f`, tree `d5bf85bd64be8b5cea59a1575b82c6a2b97be7d2`. Compared with `199dfec6da442171519841e6f8a56ebd85da3bd9`, the difference outside the hand-in files is the CPU publication test fixture. The job used Halo Hopper 1.3.0 at `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`.

All launches matched ordered rows, labels and rank-zero batch digests. The stock optimizer diagnostic recorded 398 parameters stepped once per update. Losses and gradient norms were finite. The first-step and later loss bands passed, and mean loss over steps 2–100 was 0.2363% higher cold and 0.3077% higher cached against the average of both stock launches. The diagnostic limit was 0.5%. The registered device test exercised BF16 weights and optimizer moments through an AdamWBF16 step and reload. Combined activated 180 projections with no fallback marker in either launch. [Measurements and checks](diagnostic.json)

Run the following from each fresh revision. Give each revision its own out-of-tree data root, Hub cache and compiler caches. Reuse those caches for its second command with a fresh `launch_out`. The guide sets the CUDA toolkit executable paths and cache directories. [Pinned checkouts and cache setup](../../GOLDEN_SOLUTION.md#reproduce-the-4096x1-diagnostic)

```bash
CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
HALO_QWEN3_SFT_FP8_DUAL=1 python -B scripts/benchmarks/reference/compare.py \
  measure qwen3-4b-sft-1gpu --point 4096x1 --root "$arm_root" --out "$launch_out"
```

The diagnostic covers one shape on the combined source. The earlier full grid used the FP8-only revision `ad84ca3182692d1cab06117002dcdc6edae4b8a0`, with its own timing limits. [Historical sweep and report replay](../../GOLDEN_SOLUTION.md#replay-the-archived-report)

`SHA256SUMS` covers this README and the structured diagnostic summary.
