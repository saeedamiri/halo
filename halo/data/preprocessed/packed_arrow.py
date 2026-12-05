"""Publish a prepared train split from its staged Arrow IPC stream."""

import json
import sys
from pathlib import Path

import datasets
import pyarrow as pa
from datasets import Dataset, DatasetDict
from datasets.config import DATASET_INFO_FILENAME, DATASET_STATE_JSON_FILENAME, DATASETDICT_JSON_FILENAME
from datasets.utils.py_utils import asdict

_SKELETON_STREAM = "data-00000-of-00001.arrow"


class PackedArrowPublicationError(RuntimeError):
    """The staged direct Arrow layout cannot be published."""


def supports_packed_arrow_publication() -> bool:
    """Direct publication requires the tested dataset state and Arrow stream layout."""
    return sys.platform == "linux" and datasets.__version__ == "5.0.1" and pa.__version__ == "24.0.0"


def verify_packed_train(rows: Dataset, staged: str) -> None:
    """Reopen the staged train split and require the prepared schema and rows."""
    reopened = DatasetDict.load_from_disk(staged, keep_in_memory=False).get("train")
    if reopened is None or reopened.features != rows.features or not reopened.data.table.equals(rows.data.table):
        raise PackedArrowPublicationError("The staged Arrow stream diverged from the packed train split")


def _read_control(path: Path) -> dict:
    if path.is_symlink():
        raise PackedArrowPublicationError(f"Staged Arrow control {path.name} must be a local file")
    try:
        control = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, IsADirectoryError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackedArrowPublicationError(f"Cannot read staged Arrow control {path.name}: {exc}") from exc
    if not isinstance(control, dict):
        raise PackedArrowPublicationError(f"Staged Arrow control {path.name} must contain a JSON object")
    return control


def _info_json(info: dict) -> str:
    # Keep the feature order, as Dataset.save_to_disk does.
    return json.dumps(dict(sorted(info.items())))


def _verify_direct_controls(root: Path, stream: Path, state: dict, info: str) -> None:
    if root.is_symlink() or stream.parent.is_symlink():
        raise PackedArrowPublicationError("Staged Arrow train must be inside the local stage")
    if _read_control(root / DATASETDICT_JSON_FILENAME).get("splits") != ["train"]:
        raise PackedArrowPublicationError("The staged Arrow dataset must contain only the train split")
    current = _read_control(stream.parent / DATASET_STATE_JSON_FILENAME)
    if json.dumps(current, sort_keys=True) != json.dumps(state, sort_keys=True):
        raise PackedArrowPublicationError("The staged Arrow train state differs from the prepared dataset")
    if _info_json(_read_control(stream.parent / DATASET_INFO_FILENAME)) != info:
        raise PackedArrowPublicationError("The staged Arrow train info differs from the prepared dataset")
    if stream.is_symlink() or not stream.is_file():
        raise PackedArrowPublicationError(f"Staged Arrow train file {stream.name} must be a local file")


def save_packed_train(rows: Dataset, staged: str) -> None:
    """Write the DatasetDict control files, then validate the stream through the normal reader."""
    path = Path(staged)
    root = path.parent.resolve() / path.name
    folder = root / "train"
    files = [Path(entry["filename"]) for entry in rows.cache_files]
    if root.is_symlink() or folder.is_symlink() or len(files) != 1 or files[0].parent.resolve() != folder:
        raise PackedArrowPublicationError("The packed train stream must be in the staged train directory")
    stream = folder / files[0].name
    placeholder = folder / _SKELETON_STREAM
    if stream == placeholder:
        raise PackedArrowPublicationError("The packed train stream and the skeleton must use separate files")

    skeleton = Dataset.from_dict(
        {name: [] for name in rows.column_names}, features=rows.features, info=rows.info, split=rows.split
    )
    # Match the pinned Dataset.save_to_disk state before any control is written.
    state = {
        "_data_files": [{"filename": placeholder.name}],
        "_fingerprint": skeleton._fingerprint,
        "_format_columns": skeleton._format_columns,
        "_format_kwargs": skeleton._format_kwargs.copy(),
        "_format_type": skeleton._format_type,
        "_output_all_columns": skeleton._output_all_columns,
        "_split": str(skeleton.split) if skeleton.split is not None else None,
    }
    info = _info_json(asdict(skeleton.info))
    DatasetDict({"train": skeleton}).save_to_disk(staged, num_shards={"train": 1})
    _verify_direct_controls(root, placeholder, state, info)

    state["_data_files"] = [{"filename": stream.name}]
    state["_fingerprint"] = rows._fingerprint
    state_path = folder / DATASET_STATE_JSON_FILENAME
    try:
        placeholder.unlink()
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    except FileNotFoundError as exc:
        raise PackedArrowPublicationError(f"Staged Arrow output disappeared before readback: {exc}") from exc

    _verify_direct_controls(root, stream, state, info)
    try:
        verify_packed_train(rows, staged)
    except (FileNotFoundError, pa.ArrowInvalid) as exc:
        raise PackedArrowPublicationError(f"Cannot reopen the staged direct Arrow artifact: {exc}") from exc
    except (TypeError, ValueError, KeyError, IndexError):
        # A control can change between validation and the reader's own open.
        _verify_direct_controls(root, stream, state, info)
        raise
    _verify_direct_controls(root, stream, state, info)
