"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pyarrow as pa
import tokenizers
import transformers
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)
_TEXTS_PER_ENCODING = 16


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _finish_text_ids(ids: list[int], max_length: int, eos_id: int | None, truncate: bool) -> list[int]:
    if truncate:
        cap = max_length - (eos_id is not None)
        if len(ids) > cap:
            ids = ids[:cap]
    if eos_id is not None:
        ids = ids + [eos_id]
    return ids


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id if append_eos else None

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        ids = _finish_text_ids(ids, max_length, eos_id, truncate)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def supports_text_batch_encoding(tokenizer: PreTrainedTokenizer) -> bool:
    """Direct encoding requires the tested frontend and its raw text backend state."""
    if (
        type(tokenizer) is not PreTrainedTokenizerFast
        or transformers.__version__ != "5.24.1"
        or tokenizers.__version__ != "0.23.1"
    ):
        return False
    backend = tokenizer.backend_tokenizer
    return (
        type(backend) is tokenizers.Tokenizer
        and backend.padding is None
        and backend.truncation is None
        and backend.encode_special_tokens == tokenizer.split_special_tokens
        and len(tokenizer) <= 2**31
    )


def encode_text_ids(
    texts: list[str | None],
    *,
    tokenizer: PreTrainedTokenizerFast,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    threads: int = 1,
    pack_width: int | None = None,
    packed_backend: tokenizers.Tokenizer | None = None,
) -> pa.ListArray:
    """Encode retained documents in order, and optionally clip the finished IDs for BFD."""
    documents = [text for text in texts if isinstance(text, str) and text]
    backend = packed_backend if packed_backend is not None else tokenizer.backend_tokenizer
    encode = functools.partial(backend.encode_batch_fast, add_special_tokens=False)
    if threads > 1:
        chunks = [documents[i : i + _TEXTS_PER_ENCODING] for i in range(0, len(documents), _TEXTS_PER_ENCODING)]
        # The backend releases the GIL, and callers disable its own pool when sharing it across Python threads.
        with ThreadPoolExecutor(max_workers=threads) as executor:
            encoded = [item for chunk in executor.map(encode, chunks) for item in chunk]
    else:
        encoded = encode(documents)
    eos_id = tokenizer.eos_token_id if append_eos else None
    rows = []
    for item in encoded:
        ids = _finish_text_ids(item.ids, max_length, eos_id, truncate)
        if ids:
            rows.append(ids if pack_width is None else ids[:pack_width])
    return pa.array(rows, type=pa.list_(pa.int32()))


def encode_text_batch(texts: list[str | None], **options) -> pa.Table:
    """Write stock raw-text columns with integer features even when the first batch is rejected."""
    ids = encode_text_ids(texts, **options)
    count = len(ids.values)
    ones = pa.Array.from_buffers(pa.int8(), count, [None, pa.py_buffer(b"\1" * count)])
    return pa.table({"input_ids": ids, "attention_mask": pa.ListArray.from_arrays(ids.offsets, ones)})
