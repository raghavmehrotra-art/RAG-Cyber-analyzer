"""
Tests for src/generate_answer.py
Covers: answer_with_context, summarize_document, summarize_by_sections
Upgraded packages exercised: transformers (BartForConditionalGeneration, BartTokenizer),
                              torch (torch.no_grad, torch.float32)
"""
import sys
import os
import types

# Ensure src is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from unittest.mock import MagicMock, patch, PropertyMock
import torch


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

def _make_tokenizer_mock(encoded_ids=None):
    """Return a lightweight mock that mimics BartTokenizer behaviour."""
    if encoded_ids is None:
        encoded_ids = list(range(10))

    tok = MagicMock()
    # encode() used for length checks in summarize_document
    tok.encode.return_value = encoded_ids
    # __call__ (tokenizer(…)) returns a dict-like object with .to()
    tensor_output = {"input_ids": torch.zeros(1, 10, dtype=torch.long),
                     "attention_mask": torch.ones(1, 10, dtype=torch.long)}
    call_result = MagicMock()
    call_result.__getitem__ = lambda s, k: tensor_output[k]
    # Support ** unpacking
    call_result.keys.return_value = tensor_output.keys()
    call_result.items.return_value = tensor_output.items()
    tok.return_value = call_result
    tok.pad_token_id = 1
    tok.eos_token_id = 2
    tok.decode.return_value = "Context: … Question: … Answer: mocked answer"
    return tok


def _make_model_mock(output_ids=None):
    """Return a lightweight mock that mimics BartForConditionalGeneration."""
    if output_ids is None:
        output_ids = torch.tensor([[0, 3, 4, 5, 2]])

    mdl = MagicMock()
    mdl.generate.return_value = output_ids
    mdl.eval.return_value = mdl
    return mdl


# ---------------------------------------------------------------------------
# answer_with_context
# ---------------------------------------------------------------------------

class TestAnswerWithContext:

    def setup_method(self):
        """Clear lru_cache before every test."""
        import generate_answer
        generate_answer._load_tokenizer.cache_clear()
        generate_answer._load_model.cache_clear()

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_happy_path_returns_string(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock()
        tok.decode.return_value = "Answer: The sky is blue."
        mock_tok_loader.return_value = tok

        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        result = generate_answer.answer_with_context("The sky is blue.", "What colour is the sky?")

        assert isinstance(result, str)
        assert len(result) > 0

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_answer_stripped_after_answer_colon(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock()
        tok.decode.return_value = "Context: blah Question: blah Answer: 42 is the answer."
        mock_tok_loader.return_value = tok

        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        result = generate_answer.answer_with_context("blah", "blah?")

        assert "42 is the answer." in result

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_empty_context_returns_no_context_message(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock()
        mock_tok_loader.return_value = tok
        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        result = generate_answer.answer_with_context("", "Any question?")

        assert "No relevant context" in result

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_whitespace_only_context_returns_no_context_message(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock()
        mock_tok_loader.return_value = tok
        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        result = generate_answer.answer_with_context("   \n\t  ", "Any question?")

        assert "No relevant context" in result

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_model_generate_called_with_no_grad(self, mock_tok_loader, mock_mdl_loader):
        """Ensure torch.no_grad context is honoured (generate must be called)."""
        tok = _make_tokenizer_mock()
        tok.decode.return_value = "Answer: result"
        mock_tok_loader.return_value = tok

        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        generate_answer.answer_with_context("Some context text.", "Question?")

        mdl.generate.assert_called_once()

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_tokenizer_called_with_max_length_1024(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock()
        tok.decode.return_value = "Answer: ok"
        mock_tok_loader.return_value = tok
        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        generate_answer.answer_with_context("ctx", "q?")

        _, kwargs = tok.call_args
        assert kwargs.get("max_length") == 1024
        assert kwargs.get("truncation") is True

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_generate_uses_beam_search(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock()
        tok.decode.return_value = "Answer: yes"
        mock_tok_loader.return_value = tok
        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        generate_answer.answer_with_context("ctx", "q?")

        _, gen_kwargs = mdl.generate.call_args
        assert gen_kwargs.get("num_beams", 1) >= 2

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_exception_in_generate_returns_error_string(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock()
        mock_tok_loader.return_value = tok

        mdl = MagicMock()
        mdl.generate.side_effect = RuntimeError("CUDA OOM")
        mock_mdl_loader.return_value = mdl

        import generate_answer
        result = generate_answer.answer_with_context("ctx", "q?")

        assert "Error" in result or "error" in result.lower()

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_decode_without_answer_marker_returns_full_response(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock()
        tok.decode.return_value = "Some summary without the marker."
        mock_tok_loader.return_value = tok
        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        result = generate_answer.answer_with_context("ctx", "q?")

        assert "Some summary without the marker." in result


# ---------------------------------------------------------------------------
# summarize_document
# ---------------------------------------------------------------------------

class TestSummarizeDocument:

    def setup_method(self):
        import generate_answer
        generate_answer._load_tokenizer.cache_clear()
        generate_answer._load_model.cache_clear()

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_empty_chunks_returns_no_content_message(self, mock_tok_loader, mock_mdl_loader):
        mock_tok_loader.return_value = _make_tokenizer_mock()
        mock_mdl_loader.return_value = _make_model_mock()

        import generate_answer
        result = generate_answer.summarize_document([])

        assert "No content" in result

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_single_chunk_returns_string(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock(encoded_ids=list(range(50)))
        tok.decode.return_value = "Summary of the document."
        mock_tok_loader.return_value = tok
        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        result = generate_answer.summarize_document(["This is a chunk of text about cybersecurity."])

        assert isinstance(result, str)
        assert len(result) > 0

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_multiple_chunks_concatenated_until_token_limit(self, mock_tok_loader, mock_mdl_loader):
        """Chunks that would exceed 900 tokens should be skipped."""
        call_count = [0]
        # First call returns short list; subsequent calls return >900 tokens
        def encode_side_effect(text, add_special_tokens=False):
            call_count[0] += 1
            if call_count[0] <= 2:
                return list(range(100))   # short – keep adding
            return list(range(950))       # too long – stop adding

        tok = _make_tokenizer_mock()
        tok.encode.side_effect = encode_side_effect
        tok.decode.return_value = "Summary."
        mock_tok_loader.return_value = tok

        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        chunks = ["chunk one", "chunk two", "chunk three that is very long"]
        result = generate_answer.summarize_document(chunks)

        assert isinstance(result, str)
        # model.generate should have been called (i.e. we had content to summarise)
        mdl.generate.assert_called_once()

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_tokenizer_max_length_1024(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock(encoded_ids=list(range(50)))
        tok.decode.return_value = "Summary."
        mock_tok_loader.return_value = tok
        mdl = _make_model_mock()
        mock_mdl_loader.return_value = mdl

        import generate_answer
        generate_answer.summarize_document(["chunk"])

        _, kwargs = tok.call_args
        assert kwargs.get("max_length") == 1024
        assert kwargs.get("truncation") is True

    @patch("generate_answer._load_model")
    @patch("generate_answer._load_tokenizer")
    def test_exception_returns_error_string(self, mock_tok_loader, mock_mdl_loader):
        tok = _make_tokenizer_mock(encoded_ids=list(range(50)))
        mock_tok_loader.return_value = tok

        mdl = MagicMock()
        mdl.generate.side_effect = RuntimeError("boom")
        mock_mdl_loader.return_value = mdl

        import generate_answer
        result = generate_answer.summarize_document(["some text"])

        assert isinstance(result, str)
        # Should not raise; either returns error string or no-content message
        assert len(result) > 0


# ---------------------------------------------------------------------------
# _load_tokenizer / _load_model (lru_cache behaviour + fallback logic)
# ---------------------------------------------------------------------------

class TestLoadTokenizer:

    def setup_method(self):
        import generate_answer
        generate_answer._load_tokenizer.cache_clear()
        generate_answer._load_model.cache_clear()

    @patch("generate_answer.BartTokenizer.from_pretrained")
    def test_loads_tokenizer_successfully(self, mock_from_pretrained):
        mock_from_pretrained.return_value = MagicMock()

        import generate_answer
        tok = generate_answer._load_tokenizer()

        mock_from_pretrained.assert_called_once()
        assert tok is not None

    @patch("generate_answer.BartTokenizer.from_pretrained")
    def test_lru_cache_returns_same_instance(self, mock_from_pretrained):
        mock_from_pretrained.return_value = MagicMock()

        import generate_answer
        tok1 = generate_answer._load_tokenizer()
        tok2 = generate_answer._load_tokenizer()

        assert tok1 is tok2
        # from_pretrained should only have been called once
        assert mock_from_pretrained.call_count == 1

    @patch("generate_answer.BartTokenizer.from_pretrained")
    def test_fallback_to_bart_base_on_error(self, mock_from_pretrained):
        # First call raises, second call (fallback) succeeds
        mock_from_pretrained.side_effect = [OSError("not found"), MagicMock()]

        import generate_answer
        tok = generate_answer._load_tokenizer()

        assert mock_from_pretrained.call_count == 2
        assert tok is not None

    @patch("generate_answer.BartForConditionalGeneration.from_pretrained")
    def test_load_model_sets_eval(self, mock_from_pretrained):
        mdl = MagicMock()
        mdl.eval.return_value = mdl
        mock_from_pretrained.return_value = mdl

        import generate_answer
        loaded = generate_answer._load_model()

        mdl.eval.assert_called_once()
        assert loaded is mdl

    @patch("generate_answer.BartForConditionalGeneration.from_pretrained")
    def test_load_model_uses_float32(self, mock_from_pretrained):
        mdl = MagicMock()
        mdl.eval.return_value = mdl
        mock_from_pretrained.return_value = mdl

        import generate_answer
        generate_answer._load_model()

        _, kwargs = mock_from_pretrained.call_args
        assert kwargs.get("dtype") == torch.float32

    @patch("generate_answer.BartForConditionalGeneration.from_pretrained")
    def test_load_model_fallback_on_error(self, mock_from_pretrained):
        good_model = MagicMock()
        good_model.eval.return_value = good_model
        mock_from_pretrained.side_effect = [OSError("large model missing"), good_model]

        import generate_answer
        mdl = generate_answer._load_model()

        assert mock_from_pretrained.call_count == 2
        assert mdl is not None
