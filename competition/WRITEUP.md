# Less time getting text ready for training

Before Mistral Small 4 can train on a page of text, Halo turns the text into token IDs and packs the IDs into rows. Each row has space for up to 4,096 tokens. Halo keeps track of where every document ends, so two documents can share a row and still be treated separately during training.

## What changed in the timings

Preparing 100,000 FineWeb-Edu documents took about 29 seconds on stock Halo and 2.3 seconds on the optimized version, about 13 times as many documents per second. Those are median times on 16 pinned Linux CPU cores. The clock stops when Halo first reopens the saved dataset. Both versions produced the same token IDs and document boundaries in the same order. [Kit report and output checks](evidence/cpu16/README.md#paired-runs)

With the inputs already on disk, the whole launch took about 45 seconds on stock and 19 seconds on the optimized version. Separate clean-checkout commands starting with empty caches took about 72 and 46 seconds, or about 36% less time with downloads and data setup included. [Cold setup and timings](REPRODUCE.md#single-arm-command)

## Where Halo saves time

Halo reads documents directly from Arrow, the table format used for the text. It checks each full document and turns the part that can fit in a row into token IDs. Documents outside the fast encoder's coverage use the usual tokenizer in their original positions. Workers free their temporary space after each group, and the writer saves the groups in order.

Halo reads the tokenizer files once for setup. The fast encoder and its fallback share those bytes while Halo prepares the encoder and packer in parallel. It keeps the release's chat template for replay. If an installed tokenizer frontend could choose a different vocabulary, Halo uses the ordinary loader.

## Which versions ran

The Linux comparison measured stock `f08583f6` and optimized `499804ec`. The latter shares its Halo runtime and data tests with implementation commit `67b67afd`. The draft also includes documentation and demo changes. A judged result on a different tree needs organizer confirmation or a matched run on that tree. The kit checks passed. The original hosted release stayed withheld because the job exceeded a separate local scheduling limit. Training-step time, full training time and a competition score remain pending. [Source revisions and release status](evidence/cpu16/README.md)

The earlier V3 archive measured stock and V3 at about 23 and 4.8 seconds through saved output. A separate Windows test compared V3 with the follow-up and saved about 53%, from 12 to 5.6 seconds. That Windows clock covered tokenizer setup through packed rows in memory. Both arms used the same inputs and pre-imported tokenizer classes. [Earlier V3 comparison](comparison.json) · [Windows diagnostic](REPRODUCE.md#windows-diagnostic)

## Materials

- The text came from the `sample-10BT` subset of `HuggingFaceFW/fineweb-edu` at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. [Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)
- The tokenizer files came from `mistralai/Mistral-Small-4-119B-2603` at revision `a11f36bebf709121056b1dbcc943d1c6afbe494d`. [Pinned release](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)

## Platforms used

Hugging Face Hub supplied the dataset and tokenizer files. Hugging Face Jobs hosted the Linux CPU comparisons. The V3-to-follow-up diagnostic ran locally on Windows.

Team lead: @saeedamiri
