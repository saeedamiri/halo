import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import encode_text_ids
from halo.data.preprocessed.packed_text import build_packed_prefix_backend, resolve_packed_backend_state


@pytest.mark.parametrize("append_eos", [False, True])
def test_packed_backend_limits_only_the_finished_prefix(append_eos):
    vocabulary = {"[UNK]": 0, "</s>": 1, "a": 2, "b": 3, "ab": 4, "é": 5, "e": 6, "́": 7}
    upstream = Tokenizer(models.BPE(vocabulary, [("a", "b")], unk_token="[UNK]"))
    upstream.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=upstream, eos_token="</s>", unk_token="[UNK]")
    snapshot = tokenizer.backend_tokenizer.to_str()
    texts = ["ab", "ab " * 5000, "ab" * 3000, "a é é </s>", "</s></s>", "a 🌍 b"]

    full = encode_text_ids(texts, tokenizer=tokenizer, max_length=4, append_eos=append_eos, truncate=False)
    assert len(full[1].as_py()) > 4096
    for width in (1, 2, 4, 4095, 4096):
        private = build_packed_prefix_backend(snapshot, width)
        capped = encode_text_ids(
            texts,
            tokenizer=tokenizer,
            max_length=width,
            append_eos=append_eos,
            truncate=False,
            pack_width=width,
            packed_backend=private,
        )
        assert capped.to_pylist() == [ids[:width] for ids in full.to_pylist()]
        with pytest.raises(TypeError):
            private.encode_batch_fast(["ab " * 4097 + "\ud800"], add_special_tokens=False)
    assert tokenizer.backend_tokenizer.to_str() == snapshot
    assert resolve_packed_backend_state(tokenizer) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
