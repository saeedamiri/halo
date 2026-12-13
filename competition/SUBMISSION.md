# Qwen3-4B data preparation

- Track `opt-hf`, category `data-processing`
- Model `Qwen/Qwen3-4B-Instruct-2507`
- Reference row `qwen3-4b-data-processing-cpu16`
- Team lead @saeedamiri
- Planned public fork branch [`submit/opt-hf`](https://github.com/saeedamiri/halo/tree/submit/opt-hf)
- [Writeup](https://huggingface.co/spaces/Saeied/halo-qwen)

## What changed

Halo streams eligible local Parquet text through a native Qwen3 tokenizer and packer. Each worker tokenizes and packs its document groups before writing Arrow output in source order. The path verifies tokenizer assets before using them and preserves the stock token IDs and packed document boundaries. Unsupported inputs use Halo's standard preparation path.

## Result

The matched FineWeb-Edu comparison against `d1828363` and the cold command duration are pending. The manifest leaves measured values empty. This entry covers offline data preparation. Training step time and full training duration are unmeasured.

## Reproduction

```bash
python -B scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Run on each clean checkout in the Halo 1.3.0 image with separate scratch roots. The entry uses Halo's unmodified reference kit, the public Qwen3 tokenizer snapshot, and the `sample-10BT` subset of FineWeb-Edu. See the [reproduction guide](GOLDEN_SOLUTION.md) for the comparison and its checks.

## Acknowledgment

@saeedamiri read and accepted the rules on 2026-12-02.
