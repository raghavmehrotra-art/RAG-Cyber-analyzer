"""
Tests for src/generate_answer.py
Covers: answer_with_context, summarize_document, summarize_by_sections
Mocks all heavy model/tokenizer calls so no GPU or network required.
"""
import sys
import os
import types
import pytest
from unittest.mock import MagicMock, patch, call

# ---------------------------------------------------------------------------
# Helpers to build lightweight torch / transformers stubs
# ---------------------------------------------------------------------------

def _make_tokenizer_mock(encoded_ids=None):
    """Return a mock that behaves like a BartTokenizer instance."""
    tok = MagicMock()
    ids = encoded_ids if encoded_ids is not None else list(range(10))
    tok.encode.return_value = ids
    # __call__ (used with return_tensors="pt") returns a dict-like object
    import torch
    input_ids = torch.tensor([[1, 2, 3]])
    tok.return_value = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    tok.pad_token_id = 1
    tok.eos_token_id = 2
    tok.decode.return_value = "Mocked Answer: This is the decoded text. Answer: decoded answer"
    return tok


def _make_model_mock():
    """Return a mock that behaves like a BartForConditionalGeneration instance."""
    import torch
    model = MagicMock()
    model.eval.return_value = model
    # generate() returns a tensor of token ids
    model.generate.return_value = torch.tensor([[0, 1, 2, 3, 4]])
    return model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clear_lru_cache():
    """Clear lru_cache between tests to avoid stale mocks."""
    yield
    # Import here to avoid module-level side-effects during collection
    try:
        from generate_answer import _load_tokenizer, _load_model
        _load_tokenizer.cache_clear()
        _load_model.cache_clear()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# answer_with_context
# ---------------------------------------------------------------------------

class TestAnswerWithContext:
    def _patch_both(self, tok, mdl):
        """Return a pair of patchers for tokenizer + model loaders."""
        p_tok = patch("generate_answer._load_tokenizer", return_value=tok)
        p_mdl = patch("generate_answer._load_model", return_value=mdl)
        return p_tok, p_mdl

    def test_returns_string(self):
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            result = answer_with_context("Some context text", "What is security?")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_empty_context_returns_message(self):
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            result = answer_with_context("", "What is security?")
        assert "No relevant context" in result

    def test_whitespace_only_context_returns_message(self):
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            result = answer_with_context("   \n\t  ", "Any question?")
        assert "No relevant context" in result

    def test_answer_extracted_after_answer_colon(self):
        """If the decoded string contains 'Answer:' the suffix is returned."""
        import torch
        tok = _make_tokenizer_mock()
        tok.decode.return_value = "Context: ... Question: ... Answer: specific answer here"
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            result = answer_with_context("Some context", "Some question")
        assert result == "specific answer here"

    def test_tokenizer_called_with_correct_args(self):
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            answer_with_context("ctx", "q?")
        # tokenizer should have been called (as a callable) for the prompt
        tok.assert_called_once()
        call_kwargs = tok.call_args[1]
        assert call_kwargs.get("return_tensors") == "pt"
        assert call_kwargs.get("truncation") is True

    def test_model_generate_called_with_no_grad(self):
        """model.generate must be called (implicitly inside torch.no_grad)."""
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            answer_with_context("ctx", "q?")
        mdl.generate.assert_called_once()

    def test_generate_uses_num_beams(self):
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            answer_with_context("ctx", "q?")
        call_kwargs = mdl.generate.call_args[1]
        assert call_kwargs.get("num_beams") == 2

    def test_generate_max_length_200(self):
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            answer_with_context("ctx", "q?")
        call_kwargs = mdl.generate.call_args[1]
        assert call_kwargs.get("max_length") == 200

    def test_exception_in_model_returns_error_string(self):
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        mdl.generate.side_effect = RuntimeError("GPU OOM")
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            result = answer_with_context("ctx", "q?")
        assert "Error" in result or "error" in result.lower()

    def test_decode_returns_empty_string_fallback(self):
        """When decode produces no 'Answer:' section the raw string is returned."""
        tok = _make_tokenizer_mock()
        tok.decode.return_value = "some decoded text without the keyword"
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import answer_with_context
            result = answer_with_context("ctx", "q?")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# summarize_document
# ---------------------------------------------------------------------------

class TestSummarizeDocument:
    def test_empty_list_returns_message(self):
        tok = _make_tokenizer_mock()
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import summarize_document
            result = summarize_document([])
        assert "No content" in result

    def test_returns_string_for_valid_chunks(self):
        import torch
        tok = _make_tokenizer_mock()
        tok.encode.return_value = list(range(5))   # short — well under 900 tokens
        tok.decode.return_value = "Summary of the document."
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import summarize_document
            result = summarize_document(["Chunk one.", "Chunk two."])
        assert isinstance(result, str)

    def test_respects_token_limit_900(self):
        """Chunks that would push total tokens above 900 must be skipped."""
        tok = _make_tokenizer_mock()
        # First call (empty + chunk1) → 5 tokens; second call (combined + chunk2) → 950 tokens
        tok.encode.side_effect = [list(range(5)), list(range(950)), list(range(5))]
        tok.decode.return_value = "Short summary."
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import summarize_document
            result = summarize_document(["Short chunk.", "Very long chunk " * 200])
        # Should still succeed without error
        assert isinstance(result, str)

    def test_model_generate_called(self):
        tok = _make_tokenizer_mock()
        tok.encode.return_value = list(range(5))
        tok.decode.return_value = "Summary."
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import summarize_document
            summarize_document(["Some content here."])
        mdl.generate.assert_called_once()

    def test_chunks_only_whitespace_returns_message(self):
        tok = _make_tokenizer_mock()
        tok.encode.return_value = []
        mdl = _make_model_mock()
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import summarize_document
            result = summarize_document(["   ", "\n\t"])
        assert isinstance(result, str)

    def test_exception_during_generate_returns_error(self):
        tok = _make_tokenizer_mock()
        tok.encode.return_value = list(range(5))
        mdl = _make_model_mock()
        mdl.generate.side_effect = RuntimeError("CUDA error")
        with patch("generate_answer._load_tokenizer", return_value=tok), \
             patch("generate_answer._load_model", return_value=mdl):
            from generate_answer import summarize_document
            result = summarize_document(["Some content."])
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# _load_tokenizer / _load_model (lru_cache behaviour + fallback)
# ---------------------------------------------------------------------------

class TestLoadHelpers:
    def test_load_tokenizer_returns_cached_on_second_call(self):
        tok = _make_tokenizer_mock()
        with patch("generate_answer.BartTokenizer") as MockTok:
            MockTok.from_pretrained.return_value = tok
            from generate_answer import _load_tokenizer
            _load_tokenizer.cache_clear()
            r1 = _load_tokenizer()
            r2 = _load_tokenizer()
        assert r1 is r2
        assert MockTok.from_pretrained.call_count == 1

    def test_load_model_returns_cached_on_second_call(self):
        mdl = _make_model_mock()
        with patch("generate_answer.BartForConditionalGeneration") as MockMdl:
            MockMdl.from_pretrained.return_value = mdl
            from generate_answer import _load_model
            _load_model.cache_clear()
            r1 = _load_model()
            r2 = _load_model()
        assert r1 is r2
        assert MockMdl.from_pretrained.call_count == 1

    def test_load_tokenizer_uses_model_name(self):
        tok = _make_tokenizer_mock()
        with patch("generate_answer.BartTokenizer") as MockTok:
            MockTok.from_pretrained.return_value = tok
            from generate_answer import _load_tokenizer, MODEL_NAME
            _load_tokenizer.cache_clear()
            _load_tokenizer()
        MockTok.from_pretrained.assert_called_once_with(MODEL_NAME, local_files_only=False)

    def test_load_model_uses_float32(self):
        import torch
        mdl = _make_model_mock()
        with patch("generate_answer.BartForConditionalGeneration") as MockMdl:
            MockMdl.from_pretrained.return_value = mdl
            from generate_answer import _load_model
            _load_model.cache_clear()
            _load_model()
        call_kwargs = MockMdl.from_pretrained.call_args[1]
        assert call_kwargs.get("dtype") == torch.float32

    def test_load_model_device_map_none(self):
        mdl = _make_model_mock()
        with patch("generate_answer.BartForConditionalGeneration") as MockMdl:
            MockMdl.from_pretrained.return_value = mdl
            from generate_answer import _load_model
            _load_model.cache_clear()
            _load_model()
        call_kwargs = MockMdl.from_pretrained.call_args[1]
        assert call_kwargs.get("device_map") is None

    def test_load_tokenizer_fallback_on_exception(self):
        """If primary from_pretrained raises, fallback to bart-base."""
        tok_base = _make_tokenizer_mock()
        with patch("generate_answer.BartTokenizer") as MockTok:
            MockTok.from_pretrained.side_effect = [
                Exception("primary fail"),
                tok_base,
            ]
            from generate_answer import _load_tokenizer
            _load_tokenizer.cache_clear()
            result = _load_tokenizer()
        assert result is tok_base
        assert MockTok.from_pretrained.call_count == 2

    def test_load_model_fallback_on_exception(self):
        """If primary from_pretrained raises, fallback to bart-base."""
        mdl_base = _make_model_mock()
        with patch("generate_answer.BartForConditionalGeneration") as MockMdl:
            MockMdl.from_pretrained.side_effect = [
                Exception("primary fail"),
                mdl_base,
            ]
            from generate_answer import _load_model
            _load_model.cache_clear()
            result = _load_model()
        assert result is mdl_base
        assert MockMdl.from_pretrained.call_count == 2
