# Faster packed dataset preparation for Mistral Small 4

The `opt-mistral` draft uses the `data-processing` row `mistral-small-4-data-processing-cpu16` for `mistralai/Mistral-Small-4-119B-2603`. The planned public branch is `submit/opt-mistral-v3`, pending publication. The cutoff is December 14, 2026 at 08:59 CET. [Competition dates](https://github.com/whitecircle/halo/blob/e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9/README.md#dates)

## What changed

Halo reads Arrow text buffers directly and encodes the token prefix needed for packing. Documents outside the native encoder's exact coverage use the reference tokenizer in their original positions. Packing workers release working memory when a group finishes. Completed groups keep their output reservation until the writer publishes them in input order.

## Historical CPU result

The same pinned FineWeb-Edu sample and tokenizer were used on one node with 16 pinned CPUs and GPUs hidden. Each comparison interleaved four timed pairs and used one warm-up per arm. The bake clock starts immediately before Halo runs preparation and ends after the published Arrow artifact first reopens. It includes native setup, encoding, packing and publication. Whole-launch time also includes process startup and output verification.

| Historical control | Median bake, control to V3 | Median whole launch, control to V3 |
| --- | ---: | ---: |
| Stock Halo | 22.623 s to 4.8425 s | 36.35 s to 18.80 s |
| V2 R2 | 19.276 s to 4.826 s | 33.25 s to 18.70 s |

V3 was faster in every timed pair. All 20 reopens matched on 22,345 rows, 91,192,682 token IDs, the full digest and all 88 ordered blocks over `input_ids` and `seq_lengths`. Readback also matched schema and metadata after removing the creation timestamp, and verified causal sequence boundaries.

The manifest declares competition ancestor `37fee13fca39a47b7ee4d3b357ec468f66b514ff`. The stock archive used descendant `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`, whose newer kit matches the candidate's copy. The kit withholds a manifest result when its files differ from the declared base's copy. The historical archive also lacks the first provider chunk timestamp needed for its exact release-clock check. Standalone tokenization throughput and end-to-end training speed remain unmeasured. [Pinned benchmark rules](https://github.com/whitecircle/halo/blob/e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9/README.md#measuring-an-optimization)

## How to reproduce

```bash
env -u OMP_NUM_THREADS -u RAYON_NUM_THREADS HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false python -B scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Run inside the public Halo image. The clean-checkout run on each side and the duration from an empty scratch root and Hub cache are pending. [Source pins, scratch setup and readback](REPRODUCE.md)

## What it builds on

The work uses Halo's reference row, the public FineWeb-Edu sample and the Mistral Small 4 tokenizer. Third-party work attribution remains pending participant confirmation.

## Platforms used

Hugging Face Hub supplied the dataset and tokenizer files. Hugging Face Jobs hosted the two historical CPU comparisons. Team lead is @saeedamiri.

## Acknowledgment

@saeedamiri read and accepted the rules on 2026-12-02.
