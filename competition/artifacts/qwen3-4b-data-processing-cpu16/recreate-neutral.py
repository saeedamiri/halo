"""Rebuild the measured checkout from the stock and submission Git objects."""

import os
from pathlib import Path
import subprocess
import tempfile


BASE = "d18283633f241412d888c2d9a3c3858698be38bd"
BASE_TREE = "05b7fb64f6330ec1b6d8f03c68001d8760a186c8"
TREE = "a20466472f9a7cf6365514c4a54542c202f17a38"
HEAD = "ccfcdeb0ab649d9f244b318d552bfc74a2279fb2"
FIXTURE = b"tests/cpu/data/test_prepare_dataset_publish.py"


def git(*args, env, data=None):
    return subprocess.run(
        ["git", *args], env=env, input=data, stdout=subprocess.PIPE, check=True
    ).stdout


def main():
    env = os.environ | {"GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"}
    if git("rev-parse", f"{BASE}^{{tree}}", env=env).strip().decode() != BASE_TREE:
        raise SystemExit("Stock tree differs from the measured stock tree")

    changed = git("diff", "--no-renames", "--name-only", "-z", BASE, "HEAD", env=env).split(b"\0")
    paths = [os.fsdecode(path) for path in changed if path and path != FIXTURE and not path.startswith(b"competition/")]
    if len(paths) != 13:
        raise SystemExit("Expected the 13 measured source paths")
    entries = git("ls-tree", "-rz", "HEAD", "--", *paths, env=env)
    with tempfile.TemporaryDirectory() as scratch:
        env["GIT_INDEX_FILE"] = str(Path(scratch) / "index")
        git("read-tree", BASE, env=env)
        git("update-index", "-z", "--index-info", data=entries, env=env)
        tree = git("write-tree", env=env).strip().decode()
    if tree != TREE:
        raise SystemExit(f"Projection produced tree {tree}, expected {TREE}")

    identity = "Benchmark Source <benchmark@example.invalid> 1700000000 +0000"
    commit = (
        f"tree {tree}\nparent {BASE}\nauthor {identity}\ncommitter {identity}\n\n"
        "Benchmark source snapshot\n"
    ).encode("ascii")
    head = git("hash-object", "-t", "commit", "--stdin", data=commit, env=env).strip().decode()
    if head != HEAD:
        raise SystemExit(f"Projection produced commit {head}, expected {HEAD}")
    git("hash-object", "-w", "-t", "commit", "--stdin", data=commit, env=env)
    print(head)


if __name__ == "__main__":
    main()
