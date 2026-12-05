"""Publish a prepared train split from its staged Arrow IPC stream."""

import json
import sys
from pathlib import Path

import datasets
import pyarrow as pa
from datasets import Dataset, DatasetDict
from datasets.config import DATASET_INFO_FILENAME, DATASET_STATE_JSON_FILENAME, DATASETDICT_JSON_FILENAME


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


def _stream_path(folder: Path, state: dict) -> Path:
    files = state.get("_data_files")
    entry = files[0] if isinstance(files, list) and len(files) == 1 else None
    name = entry.get("filename") if isinstance(entry, dict) else None
    if not isinstance(name, str) or not name or Path(name).name != name or name == ".." or "\0" in name:
        raise PackedArrowPublicationError("Staged Arrow state must name one file in the train directory")
    path = folder / name
    if path.is_symlink() or not path.is_file():
        raise PackedArrowPublicationError(f"Staged Arrow train file {name} must be a local file")
    return path


def _verify_direct_controls(root: Path, stream: Path, state: dict, info: dict) -> None:
    if root.is_symlink() or stream.parent.is_symlink():
        raise PackedArrowPublicationError("Staged Arrow train must be inside the local stage")
    if _read_control(root / DATASETDICT_JSON_FILENAME).get("splits") != ["train"]:
        raise PackedArrowPublicationError("The staged Arrow dataset must contain only the train split")
    current = _read_control(stream.parent / DATASET_STATE_JSON_FILENAME)
    if _stream_path(stream.parent, current) != stream:
        raise PackedArrowPublicationError("Staged Arrow state points to a different train stream")
    if any(key not in current or current[key] != value for key, value in state.items() if key != "_data_files"):
        raise PackedArrowPublicationError("The staged Arrow train state changed before publication")
    if _read_control(stream.parent / DATASET_INFO_FILENAME) != info:
        raise PackedArrowPublicationError("The staged Arrow train info changed before publication")


def save_packed_train(rows: Dataset, staged: str) -> None:
    """Write the DatasetDict control files, then validate the stream through the normal reader."""
    path = Path(staged)
    root = path.parent.resolve() / path.name
    folder = root / "train"
    files = [Path(entry["filename"]) for entry in rows.cache_files]
    if root.is_symlink() or folder.is_symlink() or len(files) != 1 or files[0].parent.resolve() != folder:
        raise PackedArrowPublicationError("The packed train stream must be in the staged train directory")
    stream = folder / files[0].name

    skeleton = Dataset.from_dict(
        {name: [] for name in rows.column_names}, features=rows.features, info=rows.info, split=rows.split
    )
    DatasetDict({"train": skeleton}).save_to_disk(staged, num_shards={"train": 1})
    state_path = folder / DATASET_STATE_JSON_FILENAME
    state = _read_control(state_path)
    if "_split" not in state or state["_split"] != (str(rows.split) if rows.split is not None else None):
        raise PackedArrowPublicationError("The staged Arrow train state carries a different split")
    placeholder = _stream_path(folder, state)
    if placeholder == stream:
        raise PackedArrowPublicationError("Staged Arrow state must name the placeholder before replacing it")
    state["_data_files"] = [{"filename": stream.name}]
    state["_fingerprint"] = rows._fingerprint
    info = _read_control(folder / DATASET_INFO_FILENAME)
    try:
        placeholder.unlink()
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    except FileNotFoundError as exc:
        raise PackedArrowPublicationError(f"Staged Arrow output disappeared before readback: {exc}") from exc

    _verify_direct_controls(root, stream, state, info)
    try:
        verify_packed_train(rows, staged)
    except (FileNotFoundError, pa.ArrowInvalid, KeyError, IndexError) as exc:
        raise PackedArrowPublicationError(f"Cannot reopen the staged direct Arrow artifact: {exc}") from exc
    except (TypeError, ValueError):
        # A control can change between validation and the reader's own open.
        _verify_direct_controls(root, stream, state, info)
        raise
    _verify_direct_controls(root, stream, state, info)
