# Qwen3-4B CPU data preparation

Halo verifies the serialized Qwen3 tokenizer, streams local Parquet text to the packing workers, and writes the packed Arrow streams directly. Workers process the same document groups as the stock bake and preserve token IDs and document boundaries. Halo can also use native tokenization through its dataset map when streaming is unavailable. Unsupported tokenizer states use the standard tokenizer. [Preparation reference](../agent-docs/data/dataset-preparation.md)

## Reference comparison

Use the Halo 1.3.0 image in a clean checkout. The stock base is `d18283633f241412d888c2d9a3c3858698be38bd` and the preparation code is frozen at `e959c693e7fa51b259567206804f964eae1ed5f8`. The stock row uses 16 pinned CPUs, the `Qwen/Qwen3-4B-Instruct-2507` tokenizer at `cdbee75f17c01a7cc42f958dc650907174af0554`, and 100,000 rows of `HuggingFaceFW/fineweb-edu` `sample-10BT` at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. The row's config enables packed raw text with appended EOS and a 4,096-token packing width. It uses no random seed.

Run the stock comparison on one node with a fresh directory on mounted scratch. The kit runs a discarded warm-up and three interleaved measured launches per side.

```bash
scratch=$(mktemp -d "${HALO_DATA_ROOT:?set HALO_DATA_ROOT to mounted scratch}/qwen3-cpu16.XXXXXX")
python -B scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base d18283633f241412d888c2d9a3c3858698be38bd --root "$scratch" --out "$scratch/result"
python -B scripts/benchmarks/reference/compare.py report "$scratch/result"
```

Save the full kit report and launch evidence. Check that the head identifies the checkout, the head launch logs show native streaming, and the kit accepts the input, packed output digests and timing checks. Use the resulting `result` block in [the manifest](submission.yaml).

## Cold reproduction

Run the manifest command on each revision with a separate empty scratch directory and Hugging Face cache. Record the full command duration including tokenizer and dataset setup. Compare `batch_digests_sha256` on the two `REFERENCE_RESULT` lines.

```bash
cold=$(mktemp -d "${HALO_DATA_ROOT:?set HALO_DATA_ROOT to mounted scratch}/qwen3-cold.XXXXXX")
export HALO_DATA_ROOT="$cold" REF_ROOT="$cold/reference" HF_HOME="$cold/hf" HF_HUB_CACHE="$cold/hf/hub" HF_DATASETS_CACHE="$cold/hf/datasets"
time -p python -B scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

## Historical measurement

The archived comparison of stock `37fee13f` and candidate `c222231d` measured 3,112.6 and 85,984.5 input rows/s, respectively. Those rates correspond to about 32.1 and 1.2 seconds inside the kit's bake clock for 100,000 rows. The archived report passed its input and packed output digest checks. The cold attempt yielded no valid duration. A fresh comparison and cold duration for the pinned base and this checkout are pending.
