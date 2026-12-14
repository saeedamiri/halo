"""Reconstruct a measured Git snapshot using only the stock and checkout objects."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


BASE = "d18283633f241412d888c2d9a3c3858698be38bd"
BASE_TREE = "05b7fb64f6330ec1b6d8f03c68001d8760a186c8"
CPU_PATHS = (
    "agent-docs/data/dataset-preparation.md",
    "halo/data/pipeline/coordinated_map.py",
    "halo/data/preprocessed/packed_arrow.py",
    "halo/data/preprocessed/packed_bfd.c",
    "halo/data/preprocessed/parquet_snappy.py",
    "halo/data/preprocessed/preparation.py",
    "halo/data/preprocessed/prepare_dataset_tool.py",
    "halo/data/preprocessed/qwen3_native.py",
    "halo/data/preprocessed/qwen3_split_bpe.c",
    "halo/data/preprocessed/streaming_parquet.py",
    "halo/data/preprocessed/tokenization.py",
    "tests/cpu/data/test_parquet_snappy.py",
    "tests/cpu/data/test_qwen3_native_preparation.py",
)
FP8_PATHS = (
    "halo/kernels/fp8_dual_cast.py",
    "halo/kernels/fp8_linear.py",
    "halo/model_loading/qwen3_fp8.py",
    "scripts/training/sft.py",
    "tests/cpu/model_loading/test_qwen3_fp8_sft.py",
    "tests/gpu/kernels/test_qwen3_fp8_linear.py",
    "tests/gpu/manifest.py",
)
SNAPSHOTS = {
    "cpu": (
        CPU_PATHS,
        "a20466472f9a7cf6365514c4a54542c202f17a38",
        "ccfcdeb0ab649d9f244b318d552bfc74a2279fb2",
        1700000000,
    ),
    "historical-sft": (
        FP8_PATHS,
        "cb11f2e5c20044b2dce6b7a7c62ef56d0856b08d",
        "ad84ca3182692d1cab06117002dcdc6edae4b8a0",
        1797120000,
    ),
    "combined-sft": (
        (*CPU_PATHS, *FP8_PATHS, "agent-docs/reference/configuration-reference.md"),
        "d5bf85bd64be8b5cea59a1575b82c6a2b97be7d2",
        "7c979ce2d04f46db8ab34073249c795dbe9e549f",
        1797120000,
    ),
    "combined-grid": (
        (
            *CPU_PATHS,
            *FP8_PATHS,
            "agent-docs/reference/configuration-reference.md",
            "tests/cpu/data/test_prepare_dataset_publish.py",
        ),
        "5f248eb1dd0494251b5b664e5b01936c5d7df17d",
        "cf33327dd7d665ad456713d8bc1b211bec775c18",
        1700000000,
    ),
}


def git(*args, env, data=None):
    return subprocess.run(
        ["git", *args], env=env, input=data, stdout=subprocess.PIPE, check=True
    ).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", choices=SNAPSHOTS)
    parser.add_argument("--source", default="HEAD", help="Git revision holding the measured files")
    args = parser.parse_args()
    paths, expected_tree, expected_commit, timestamp = SNAPSHOTS[args.snapshot]
    env = os.environ | {"GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"}
    if git("rev-parse", f"{BASE}^{{tree}}", env=env).strip().decode("ascii") != BASE_TREE:
        raise SystemExit("Stock tree differs from the measured stock tree")

    source = git("rev-parse", "--verify", "--end-of-options", f"{args.source}^{{commit}}", env=env)
    entries = git("ls-tree", "-rz", source.strip().decode("ascii"), "--", *paths, env=env)
    with tempfile.TemporaryDirectory() as scratch:
        index_env = env | {"GIT_INDEX_FILE": str(Path(scratch) / "index")}
        git("read-tree", BASE, env=index_env)
        git("update-index", "-z", "--index-info", data=entries, env=index_env)
        tree = git("write-tree", env=index_env).strip().decode("ascii")
    if tree != expected_tree:
        raise SystemExit(f"Projection produced tree {tree}, expected {expected_tree}")

    identity = f"Benchmark Source <benchmark@example.invalid> {timestamp} +0000"
    commit = (
        f"tree {tree}\nparent {BASE}\nauthor {identity}\ncommitter {identity}\n\n"
        "Benchmark source snapshot\n"
    ).encode("ascii")
    snapshot = git("hash-object", "-t", "commit", "--stdin", data=commit, env=env).strip().decode("ascii")
    if snapshot != expected_commit:
        raise SystemExit(f"Projection produced commit {snapshot}, expected {expected_commit}")
    git("hash-object", "-w", "-t", "commit", "--stdin", data=commit, env=env)
    print(snapshot)


if __name__ == "__main__":
    main()
