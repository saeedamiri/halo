# Faster packed dataset preparation for Mistral Small 4

- Track `opt-mistral`, category `data-processing`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Reference row `mistral-small-4-data-processing-cpu16`
- Public fork branch [submit/opt-mistral](https://github.com/saeedamiri/halo/tree/submit/opt-mistral)
- Team lead @saeedamiri

## What changed

Halo reads directly from Arrow buffers and converts the prefix that can fit in a packed row into token IDs. Documents outside the native encoder's exact coverage go to the reference tokenizer in their original positions. Packing workers free their working memory when each group finishes, and the writer saves complete groups in input order.

One verified copy of the tokenizer files supplies both encoders, and Halo prepares the native encoder and packer in parallel. Halo keeps the release's chat template for replay and uses the ordinary loader when it cannot establish a match.

## Result

The whole-sample reference point went from **4,376.6 to 45,829.5 input rows/s**. One RTX 6000 PRO hosted three interleaved pairs after a discarded warm-up per arm. The CPU-only row masked CUDA and pinned 16 distinct cores. The preparation clock includes reopening the saved Arrow dataset. All kit checks passed, including ordered token IDs and document boundaries. [Official kit report](evidence/cpu16/official-report.txt)

The measurement used stock `f08583f6` and optimized `499804ec`. The submission shares its Halo code, tests and benchmark kit with the optimized tree. [Source and hardware evidence](evidence/cpu16/README.md)

## How to reproduce

```bash
env -u OMP_NUM_THREADS -u RAYON_NUM_THREADS HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false python -B scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

The optimized command took about 0.81 minutes in the public Halo 1.3.0 image with empty caches, including downloads and data build. [Reproduction and scratch setup](REPRODUCE.md)

## Materials and platforms

The work builds on stock Halo and its fixed reference row. Hugging Face Hub supplied the pinned public FineWeb-Edu sample and Mistral Small 4 tokenizer. Hugging Face Jobs hosted the comparison. [Writeup and materials](WRITEUP.md) ? [Interactive writeup](https://huggingface.co/spaces/Saeied/halo-mistral)

## Limits

The result covers this CPU preparation row. Training-step time, full training time and performance on other hardware are unmeasured.

## Acknowledgment

@saeedamiri read and accepted the rules on 2026-12-02.
