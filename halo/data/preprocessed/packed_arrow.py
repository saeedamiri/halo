"""Publish the complete Arrow streams produced by an offline packing map."""

import json
import sys
from pathlib import Path

import datasets
from datasets import Dataset, DatasetDict
from datasets.config import DATASET_STATE_JSON_FILENAME


def supports_packed_arrow_publication() -> bool:
    """The saved-state layout is tested on Linux with this datasets release."""
    return sys.platform == "linux" and datasets.__version__ == "5.0.1"


def save_packed_arrow(splits: dict[str, Dataset], staged: str, direct_splits: set[str]) -> None:
    """Write the DatasetDict control files and validate references to its prewritten packed streams."""
    # Let datasets write its own control files. Replace only the empty stream references and fingerprint.
    skeleton = DatasetDict(
        {
            split: Dataset.from_dict(
                {name: [] for name in rows.column_names},
                features=rows.features,
                info=rows.info,
                split=rows.split,
            )
            if split in direct_splits
            else rows
            for split, rows in splits.items()
        }
    )
    skeleton.save_to_disk(staged, num_shards={split: 1 if split in direct_splits else None for split in splits})
    for split in direct_splits:
        rows = splits[split]
        folder = (Path(staged) / split).resolve()
        state_path = folder / DATASET_STATE_JSON_FILENAME
        state = json.loads(state_path.read_text(encoding="utf-8"))
        (folder / state["_data_files"][0]["filename"]).unlink()
        files = [Path(entry["filename"]).resolve() for entry in rows.cache_files]
        if not files or len(set(files)) != len(files) or any(file.parent != folder for file in files):
            raise RuntimeError(f"Packed {split} streams must be complete and stored in the staged split directory")
        state["_data_files"] = [{"filename": file.name} for file in files]
        state["_fingerprint"] = rows._fingerprint
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        reopened = Dataset.load_from_disk(folder, keep_in_memory=False)
        if reopened.features != rows.features or not reopened.data.table.equals(rows.data.table):
            raise RuntimeError(f"Staged Arrow files diverged from the packed {split} split")
