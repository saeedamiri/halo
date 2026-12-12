# Less time getting text ready for training

Before Mistral Small 4 can train on a page of text, Halo turns the text into token IDs and packs the IDs into rows. Each row has space for up to 4,096 tokens. Halo keeps track of where every document ends, so two documents can share a row and still be treated separately during training.

## Do less work on each document

The earlier optimization reads text directly from Arrow, the column format used by the dataset. On supported input, it checks the whole document and converts only the prefix that can make it into a packed row. Documents outside that path's exact coverage go to the reference tokenizer in their original positions. Packing workers free their scratch space when a group finishes. The writer holds completed groups in order until they can be written.

On the reference kit's fixed sample of 100,000 FineWeb-Edu documents, stock Halo took about **22.6 seconds** and the earlier V3 revision took about **4.8 seconds**. Those are median preparation times on 16 pinned CPUs, through the first reopening of the published Arrow dataset. The reopened rows had identical token IDs and document boundaries. [Archived stock comparison](comparison.json)

## Spend less time getting ready

The earlier version also spent time getting the tokenizer ready. The follow-up reads the verified release files once for setup. It shares the same tokenizer bytes between the fast encoder and the reference backend, and gets the encoder and packer ready in parallel. Raw text needs no chat formatting, so Halo keeps the release's chat template for a replay of the ordinary path. If an installed frontend could choose a different vocabulary, Halo lets the ordinary loader make that choice.

In a separate Windows CPU test, the earlier V3 code took about **12 seconds** and the follow-up took about **5.6 seconds**. The test ran from tokenizer setup to packed rows in memory. Both versions used the same 100,000 documents and all 11 genuine files from the pinned release. The follow-up was faster in all four alternating pairs. Every run matched the ordered token IDs and document boundaries.

The Windows test ran extracted functions with tokenizer imports completed in advance. The optional tokenizer frontend was absent. The test ended before Arrow publication. The newer revision still needs a matched reference-kit run. Training time remains unmeasured. [Reproduction and timing boundaries](REPRODUCE.md)

## Materials

- The text came from the `sample-10BT` subset of `HuggingFaceFW/fineweb-edu` at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. [Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)
- The tokenizer files came from `mistralai/Mistral-Small-4-119B-2603` at revision `a11f36bebf709121056b1dbcc943d1c6afbe494d`. [Pinned release](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)

## Platforms used

Hugging Face Hub supplied the dataset and tokenizer files. Hugging Face Jobs hosted the two historical CPU comparisons. The follow-up ran locally on Windows.

Team lead: @saeedamiri
