# CPU16 reference benchmark evidence

One RTX 6000 PRO hosted the CPU-only reference row in the Linux amd64 Halo Blackwell 1.3.0 release image. The job pinned 16 workers to 16 distinct guest-visible cores and verified a visible quota of 23 CPUs. CUDA was masked for the workload. The [hardware record](hardware-evidence.json) keeps the observed placement, driver, CPU selection and timing. The provider confirmed completion 410.435 seconds after job start. The public image manifest and its configuration were verified by digest. The provider echoed the requested image digest.

The comparison measured stock `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and optimized `499804eca971ccec29532cdd633bdd1c8c6f6b79` in the same job. The optimized source tree was `574708b5cfb56efe555b70e631bac158fc7adb99`. It shares the `halo` tree `2500ccfc7e2dcb5489e646c5dfdb114f705dcfdf` and the `tests/cpu/data` tree `3717c501211e224cde5b6cd1fd26d5d7e3987364` with implementation `67b67afd9173800c35715a7c8f483cba39a60efd` and the submission. Both arms used the unchanged kit tree `09c8f4c1b06a672e3583e3a4d0c115b70b0c533e` and [row config](../../../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml) with SHA-256 `5ec292d7736b23e1213c716bcad30267a3ee908d639c7bf9f32dd10f2f5a93ea`. The judges rerun the submitted revision.

## Paired runs

Each launch processed the same 100,000 ordered FineWeb-Edu documents using the pinned Mistral Small 4 tokenizer files. Each arm ran a discarded warm-up and three timed launches in interleaved order. The optimized route ran on all its launches. The kit includes reopening the saved Arrow dataset in its preparation clock. Whole-launch time also includes process startup and output verification.

| Launch | Stock preparation (s) | Optimized preparation (s) | Stock whole launch (s) | Optimized whole launch (s) |
| --- | ---: | ---: | ---: | ---: |
| Warm-up discarded | 22.315 | 2.240 | 36.3 | 16.2 |
| Pair 1 ? stock first | 22.932 | 2.176 | 36.7 | 16.0 |
| Pair 2 ? optimized first | 22.849 | 2.182 | 36.7 | 16.1 |
| Pair 3 ? stock first | 22.231 | 2.182 | 36.0 | 16.1 |
| Timed median | 22.849 | 2.182 | 36.7 | 16.1 |

Median throughput was 4376.559149196902 versus 45829.514207149405 input rows/s. The official gain was 10.471585701191568?. All four kit checks passed. The paired comparison took 224.5 seconds in total.

Every launch produced 22,345 packed rows and 91,192,682 token IDs. All 88 ordered blocks of token IDs and sequence lengths matched after reopening. [Readback receipts](paired-artifacts.json) ? [Kit report](official-report.txt) ? [Kit result JSON](results/result.json) ? [Comparison log](compare-run.log)

## Cold commands

Two separate clean-checkout commands started with empty scratch and caches. They took 69.05044016696047 seconds on stock and 48.630216697987635 seconds on the optimized tree, including public downloads and building the sample. Both output digests were `d3ff5e013d17733f17fa7857e9d5b786303d4af0665f0ace9ef23801cd9d92ae`. Within the paired benchmark, the kit's `cold_launches` check compares the warm-up with the timed launches. [Reproduction](../../REPRODUCE.md) ? [Cold summary](cold.json) ? [Stock measure](cold/base/measure.json) ? [Optimized measure](cold/head/measure.json)

## Record preservation

The official report and records without scratch paths are byte-exact. Path-bearing logs, rendered configurations and JSON replace the guest's scratch root with `<scratch>`. The public hardware record contains the checked placement and timing values from the same completed job. Per-launch logs and recordings are under `results/sample/`. The original job reopened the Arrow datasets and recorded their digests, counts and schema.
