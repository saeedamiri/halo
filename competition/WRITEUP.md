# Less time getting text ready for training

Before Mistral Small 4 can train on a page of text, Halo turns the text into token IDs and packs the IDs into rows. Each row has space for up to 4,096 tokens. Halo keeps track of document boundaries so documents can share a row and still be treated separately during training.

## What the benchmark measured

Halo prepared 100,000 FineWeb-Edu documents in about **22.8 seconds** on stock and **2.2 seconds** on the optimized version, about **10.5×** the preparation throughput. The preparation clock includes the first reopen of the saved Arrow dataset. With the inputs staged, the whole process from launch to exit took about 36.7 seconds on stock and 16.1 seconds on the optimized version. Those are medians from three interleaved pairs after a discarded warm-up per arm. [Official kit report and result](evidence/cpu16/README.md#paired-runs)

One RTX 6000 PRO hosted both arms. Dataset preparation ran on 16 distinct CPU cores with CUDA masked. Every launch produced the same token IDs and document boundaries in the same order. [Hardware and parity evidence](evidence/cpu16/README.md)

In two separate runs from clean checkouts and empty caches, the full command took about 69.1 seconds on stock and 48.6 seconds on the optimized version. These single observations include downloads and building the sample. Training-step time, full training time and performance on other hardware are unmeasured. [Reproduction and cold timings](REPRODUCE.md#single-arm-command)

## Where Halo saves time

Halo reads documents directly from Arrow, the table format used for the text. It checks each document and turns the part that can fit in a row into token IDs. Documents outside the fast encoder's coverage use the usual tokenizer in their original positions. Workers free their temporary space after each group, and the writer saves the groups in order.

Halo reads the tokenizer files once for setup. The fast encoder and its fallback share those bytes while Halo prepares the encoder and packer in parallel. Halo keeps the release's chat template for replay. If an installed tokenizer frontend could choose a different vocabulary, Halo uses the ordinary loader.

## Which versions ran

The run measured stock `f08583f6` and optimized `499804ec` in Halo 1.3.0. The submission shares the optimized version's Halo code, tests and benchmark kit. [Public fork branch](https://github.com/saeedamiri/halo/tree/submit/opt-mistral) · [Interactive writeup](https://huggingface.co/spaces/Saeied/halo-mistral)

## Materials

- The text came from the `sample-10BT` subset of `HuggingFaceFW/fineweb-edu` at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. [Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)
- The tokenizer files came from `mistralai/Mistral-Small-4-119B-2603` at revision `a11f36bebf709121056b1dbcc943d1c6afbe494d`. [Pinned release](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)

## Platforms used

Hugging Face Hub supplied the dataset and tokenizer files. Hugging Face Jobs hosted the scored comparison and both clean cold commands on the same node.

Team lead: @saeedamiri
