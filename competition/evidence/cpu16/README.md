# Historical CPU16 measurements

The Halo reference kit measured stock `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and optimized `499804eca971ccec29532cdd633bdd1c8c6f6b79` in one Linux x86-64 CPU job. The optimized source tree was `574708b5cfb56efe555b70e631bac158fc7adb99`. The two clean checkouts used the pinned Halo 1.3.0 image with 16 workers on 16 distinct guest-visible cores. The job had a quota of 32 CPUs, and the worker affinity was 0 through 15. Both arms used the unchanged kit tree `09c8f4c1b06a672e3583e3a4d0c115b70b0c533e` and [row config](../../../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml) with SHA-256 `5ec292d7736b23e1213c716bcad30267a3ee908d639c7bf9f32dd10f2f5a93ea`.

The measured tree and implementation commit `67b67afd9173800c35715a7c8f483cba39a60efd` share the `halo` tree `2500ccfc7e2dcb5489e646c5dfdb114f705dcfdf` and `tests/cpu/data` tree `3717c501211e224cde5b6cd1fd26d5d7e3987364`. The owner draft also contains documentation and demo changes. A judged result for a different source tree requires organizer confirmation or a matched run on that tree.

## Paired runs

The two warm-ups were discarded. The timed launch order was stock first, optimized first, then stock first. Each launch processed the same 100,000 ordered FineWeb-Edu documents with the same pinned Mistral Small 4 tokenizer files. The optimized path ran on every optimized launch. The optional tokenizer frontend was absent.

| Launch | Stock preparation (s) | Optimized preparation (s) | Stock whole launch (s) | Optimized whole launch (s) |
| --- | ---: | ---: | ---: | ---: |
| Warm-up | 28.492 | 2.311 | 44.7 | 18.6 |
| Pair 1 | 28.769 | 2.288 | 44.8 | 18.6 |
| Pair 2 | 28.483 | 2.269 | 44.6 | 18.4 |
| Pair 3 | 29.077 | 2.277 | 45.2 | 18.6 |

Preparation includes reopening the saved Arrow dataset. The median throughput was 3,475.96 versus 43,917.44 input rows/s, a 12.634607× speedup outside the kit's 2.969754% noise margin. Median whole launches were 44.8 and 18.6 seconds with the inputs staged. All four kit checks passed. The paired comparison took 277.4 seconds in total.

The readback found 22,345 packed rows and 91,192,682 token IDs. All 88 ordered blocks of token IDs and document lengths matched across the eight launches. The archive contains the unchanged [kit report](official-report.txt), its [result JSON](results/result.json), the launch recordings under `results/sample/`, and the [readback receipts](paired-artifacts.json).

## Cold commands

Two separate clean-checkout commands started with empty scratch and cache directories and downloaded the public inputs. The outer wall times were 71.676286978 seconds for stock and 45.522061427 seconds for the optimized source. Both produced the same ordered batch digest `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`. The paired kit's `cold_launches` check compares the warm-up with timed launches within that comparison. [Commands and setup](../../REPRODUCE.md#single-arm-command) · [Cold summary](cold.json) · [Stock measure](cold/base/measure.json) · [Optimized measure](cold/head/measure.json)

## Archive and release

The text report, cold files, readback receipts and launch timing JSONs are preserved byte for byte. The result JSON and eight preparation recordings replace the absolute guest scratch root with `<scratch>`. The original archive and command logs stay in private custody.

The hosted release stayed withheld under a separate local rule. The first status check still saw a running job. The later completion record counted 109 seconds of scheduling against the local 60-second limit. The benchmark kit's checks passed. The measurements describe this CPU preparation row. Training-step time, full training time and a competition score remain pending.
