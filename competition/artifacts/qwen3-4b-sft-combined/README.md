# Combined H200 SFT evidence

On one H200, steady SFT throughput rose **11.45%** by the stock kit's geometric mean over nine shapes that fit both revisions. The unchanged Halo reference kit ran the complete `qwen3-4b-sft-1gpu` row with three interleaved repeats per side. The two smallest batch-one shapes used the BF16 fallback, and the kit assigned those changes a factor of 1.0 under its noise rule. At 16k both row entries use the same fitting batch-one result. At 32k both entries share the paired out-of-memory result at batch one. All fitting repeats passed the stock input, batch, order and loss checks. [Stock report](report.txt) · [Unrounded result](reference/result.json)

The grid took 7,248.9 seconds from comparison start, including 7,076.6 seconds in its recorded launches. The rate covers the training-step window in the stock row. Full training duration is unmeasured.

Stock was `d18283633f241412d888c2d9a3c3858698be38bd`. The measured combined revision `cf33327dd7d665ad456713d8bc1b211bec775c18` has the same 22 non-competition changes as `199dfec6da442171519841e6f8a56ebd85da3bd9`. The public checkout reconstructs the measured commit with the stock competition metadata. The job used Halo Hopper 1.3.0 and enabled `HALO_QWEN3_SFT_FP8_DUAL=1`. The registered device test passed its four checks before the cold pair. [Reproduce the combined H200 grid](../../GOLDEN_SOLUTION.md#reproduce-the-combined-h200-grid) · [Device log](device-check.txt)

## Early cold pair

The job ran the stock and combined `4096x1` commands in separate clean checkouts with empty caches before starting the grid. They used the same ordered inputs, labels and canonical data, and stepped the same parameters at each optimizer update. Their losses passed the stock checks against the corresponding grid repeats. The combined launch activated 180 projections with zero fallback markers. [Stock cold command](cold-base.txt) · [Combined cold command](cold-head.txt)

| Isolated cold command | Stock | Combined |
| --- | ---: | ---: |
| Command wall time | 119.939 s | 118.043 s |
| Steady tokens/s/GPU | 16,694.53 | 17,830.88 |

Both captures witnessed the same complete cold publication at 260.575 seconds after provider start. The guest epoch began 0.091701 seconds before the provider clock's recorded start. The automated clock check rejected that offset. An independent replay matched the provider timestamps to the cold inventory in both captures, checked the guest's monotonic intervals and corroborated the runs against all six corresponding grid repeats.

The two commands in the table are measured. Charging another full cold-equivalent command per side gives 475.964 seconds for a four-launch estimate. The slowest corresponding grid repeats were 48.8 and 47.1 seconds, respectively. [Guest-relative clocks](cold.json) · [Provider-relative timing summary](cold-timing.json)

## Archive contents

| Path | Contents |
| --- | --- |
| [report.txt](report.txt), [reference/result.json](reference/result.json) | Stock report and the result that regenerates it |
| [reference/](reference/) | All 87 launches, including 25 stock fit probes, two warm-ups and 60 scheduled repeats. Each has a clock and log. There are 74 completed recordings and 13 out-of-memory launches. |
| [data/](data/) | Six canonical-data SHA-256 sidecars. The stock kit rebuilds training rows from the pinned public dataset. |
| [run.txt](run.txt), [status.json](status.json), [device-check.txt](device-check.txt) | Sweep transcript, exit and relative clock summary, and device checks |
| [cold-base/](cold-base/), [cold-head/](cold-head/) | Rendered recipes, clocks, measures, full 100-update recordings and canonical-data checksums for both cold launches |
| [cold-base-launch.log](cold-base-launch.log), [cold-head-launch.log](cold-head-launch.log) | Trainer logs for the two cold commands |
| [SHA256SUMS](SHA256SUMS) | Checksums for all 275 evidence files, including the timing summary |

The archive substitutes `/tmp/[run-root]` for the temporary guest root. It removes absolute log clocks, access notices, terminal formatting and launch identity hashes. Relative clocks, all training recordings, stock checks and the report retain their measured values. The checksums cover these public files. The raw captures and private receipt details are held separately. [Verify and replay the report](../../GOLDEN_SOLUTION.md#replay-the-combined-report)
