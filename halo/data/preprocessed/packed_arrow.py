"""Publish a prepared train split from its staged Arrow IPC stream."""

import json
import sys
from pathlib import Path

import datasets
import pyarrow as pa
from datasets import Dataset, DatasetDict
from datasets.config import DATASET_STATE_JSON_FILENAME


def supports_packed_arrow_publication() -> bool:
    """Direct publication requires the tested dataset state and Arrow stream layout."""
    return sys.platform == "linux" and datasets.__version__ == "5.0.1" and pa.__version__ == "24.0.0"


def save_packed_train(rows: Dataset, staged: str) -> None:
    """Write the DatasetDict control files, then validate the stream through the normal reader."""
    folder = (Path(staged) / "train").resolve()
    files = [Path(entry["filename"]).resolve() for entry in rows.cache_files]
    if len(files) != 1 or files[0].parent != folder:
        raise RuntimeError("The packed train stream must be in the staged train directory")

    skeleton = Dataset.from_dict(
        {name: [] for name in rows.column_names}, features=rows.features, info=rows.info, split=rows.split
    )
    DatasetDict({"train": skeleton}).save_to_disk(staged, num_shards={"train": 1})
    state_path = folder / DATASET_STATE_JSON_FILENAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    (folder / state["_data_files"][0]["filename"]).unlink()
    state["_data_files"] = [{"filename": files[0].name}]
    state["_fingerprint"] = rows._fingerprint
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    reopened = DatasetDict.load_from_disk(staged, keep_in_memory=False)["train"]
    if reopened.features != rows.features or not reopened.data.table.equals(rows.data.table):
        raise RuntimeError("The staged Arrow stream diverged from the packed train split")
