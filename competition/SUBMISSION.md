# Faster packed dataset preparation for Mistral Small 4

This draft is for `opt-mistral`, using the `data-processing` row `mistral-small-4-data-processing-cpu16` for `mistralai/Mistral-Small-4-119B-2603`. The planned public branch is `submit/opt-mistral-v3`, pending publication. The cutoff is December 14, 2026 at 08:59 CET. [Competition dates](https://github.com/whitecircle/halo/blob/e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9/README.md#dates)

## What changed

Halo reads documents directly from Arrow buffers and converts the prefix that can fit in a packed row into token IDs. Documents outside the native encoder's exact coverage go to the reference tokenizer in their original positions. Packing workers release working memory when each group finishes, and the writer publishes the completed groups in input order.

The newer revision reads the verified tokenizer files once and passes the same bytes to the encoder and its exact fallback. It also overlaps preparation of the native encoder and packer. Halo retains the release's chat template for replay and uses the ordinary loader whenever the optimized route cannot establish a match.

## Measurement status

The historical CPU comparison measured stock `f08583f6` against `499804ec` on the pinned FineWeb-Edu sample. The kit checks passed, and both versions produced the same ordered token IDs and document boundaries. The measured source shares its runtime and data-test trees with implementation commit `67b67afd`. The judged result awaits organizer confirmation or a matched run on the final source tree. The original hosted release remains withheld under a separate local scheduling rule. [Results and method](WRITEUP.md) · [Historical evidence](evidence/cpu16/README.md)

## How to reproduce

```bash
env -u OMP_NUM_THREADS -u RAYON_NUM_THREADS HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false python -B scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

The command completed in clean checkouts of both historical revisions inside the public Halo image. Each run used an empty scratch root and Hub cache. The manifest's judged duration remains pending with the judged result. [Pinned revisions, scratch setup and output checks](REPRODUCE.md)

## What it builds on

The work uses Halo's reference row, the public FineWeb-Edu sample and the Mistral Small 4 tokenizer. Third-party work attribution remains pending participant confirmation.

## Platforms used

Hugging Face Hub supplied the dataset and tokenizer files. Hugging Face Jobs hosted the Linux CPU comparisons. An earlier diagnostic ran locally on Windows. The team lead is @saeedamiri.

## Acknowledgment

@saeedamiri read and accepted the rules on 2026-12-02.
