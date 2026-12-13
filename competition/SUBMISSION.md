# Faster packed dataset preparation for Mistral Small 4

- Track `opt-mistral`, category `data-processing`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Reference row `mistral-small-4-data-processing-cpu16`
- Public fork branch `submit/opt-mistral`
- Best-use tracks none
- Team lead @saeedamiri

## What changed

Halo reads documents directly from Arrow buffers and converts the prefix that can fit in a packed row into token IDs. Documents outside the native encoder's exact coverage go to the reference tokenizer in their original positions. Packing workers release working memory when each group finishes, and the writer publishes the completed groups in input order.

The newer revision reads the verified tokenizer files once and passes the same bytes to the encoder and its exact fallback. It also overlaps preparation of the native encoder and packer. Halo retains the release's chat template for replay and uses the ordinary loader whenever the optimized route cannot establish a match.

## Result

The whole-sample reference point went from **3,476.0 to 43,917.4 input rows/s**. The kit used the pinned FineWeb-Edu sample and 16 pinned CPUs, with a discarded warm-up per arm and three interleaved pairs in one job. All kit checks passed, including ordered token IDs and document boundaries. The preparation clock includes reopening the saved Arrow dataset. [Official kit report](evidence/cpu16/official-report.txt)

The archive records stock `f08583f6` and measured revision `499804ec`. The submission branch has identical Halo code, tests and benchmark inputs and tooling. Its additional changes are documentation, the demo and archived evidence. The judges rerun the submitted revision. [Source and results](WRITEUP.md#which-versions-ran) · [Measurement archive](evidence/cpu16/README.md)

## How to reproduce

```bash
env -u OMP_NUM_THREADS -u RAYON_NUM_THREADS HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false python -B scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

The optimized command took about 0.76 minutes on CPU with the matching Halo 1.3.0 image, an empty cache and a fresh scratch root, including public downloads and data build. [Pinned revisions, scratch setup and output checks](REPRODUCE.md)

## What it builds on

The work uses Halo's reference row, the public FineWeb-Edu sample and the Mistral Small 4 tokenizer. Third-party work attribution remains pending participant confirmation.

## Platforms used

Hugging Face Hub supplied the dataset and tokenizer files. Hugging Face Jobs hosted the Linux CPU comparisons. An earlier diagnostic ran locally on Windows.

## Limits

The result covers CPU dataset preparation for this row. Training-step time, full training time and performance on other hardware are unmeasured.

## Acknowledgment

@saeedamiri read and accepted the rules on 2026-12-02.
