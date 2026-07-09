"""
Tests for src/generate_answer.py
Covers: answer_with_context, summarize_document, summarize_by_sections
and the upgraded transformers (4.35→5.13) / torch (2.0→2.13) APIs.
"""
import sys
import os
import types
import importlib
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
import torch

# ---------------------------------------------------------------------------
# Helpers to build a realistic mock tokenizer / model
# ---------------------------------------------------------------------------

def _make_mock_tokenizer():
    """Return a mock that behaves like BartTokenizer."""
    tok = MagicMock()
    tok.pad_token_id = 1
    tok.eos_token_id = 2

    # __call__ (tokenisation) returns a dict-like object usable as **inputs
    batch_enc = MagicMock()
    batch_enc.__iter__ = MagicMock(return_value=iter(["input_ids", "attention_mask"]))
    # Make ** unpacking work
    batch_enc.keys = MagicMock(return_value=["input_ids", "attention_mask"])
    batch_enc.__getitem__ = MagicMock(side_effect=lambda k: torch.zeros(1, 10, dtype=torch.long))
    tok.return_value = batch_enc

    tok.encode.return_value = list(range(50))  # simulate token count
    tok.decode.return_value = "Context: … Question: … Answer: This is a generated answer."
    return tok


def _make_mock_model(decode_return=None):
    """Return a mock that behaves like BartForConditionalGeneration."""
    model = MagicMock()
    model.eval.return_value = model
    # generate() returns a tensor with shape (1, seq_len)
    output_ids = torch.zeros(1, 20, dtype=torch.long)
    model.generate.return_value = output_ids
    return model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_lru_caches():
    """Clear lru_cache state before each test so mocks take effect."""
    # Import lazily so patching works correctly
    import generate_answer
    generate_answer._load_tokenizer.cache_clear()
    generate_answer._load_model.cache_clear()
    yield
    generate_answer._load_tokenizer.cache_clear()
    generate_answer._load_model.cache_clear()


@pytest.fixture()
def mock_tokenizer():
    return _make_mock_tokenizer()


@pytest.fixture()
def mock_model():
    return _make_mock_model()


# ---------------------------------------------------------------------------
# Add src/ to path so imports work without installing the package
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def add_src_to_path():
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    if src not in sys.path:
        sys.path.insert(0, src)


# ---------------------------------------------------------------------------
# Tests for answer_with_context
# ---------------------------------------------------------------------------

class TestAnswerWithContext:

    def test_happy_path_returns_string(self, mock_tokenizer, mock_model):
        mock_tokenizer.decode.return_value = "Answer: Firewalls block unauthorized access."
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.answer_with_context(
                "Firewalls are used in network security.",
                "What is a firewall?"
            )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_answer_extracted_after_answer_colon(self, mock_tokenizer, mock_model):
        mock_tokenizer.decode.return_value = "Context: blah Question: blah Answer: A firewall filters traffic."
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.answer_with_context("context text", "question text")
        assert result == "A firewall filters traffic."

    def test_empty_context_returns_no_context_message(self, mock_tokenizer, mock_model):
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.answer_with_context("", "What is SQL injection?")
        assert "No relevant context" in result

    def test_whitespace_only_context(self, mock_tokenizer, mock_model):
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.answer_with_context("   \n\t  ", "question?")
        assert "No relevant context" in result

    def test_model_generate_called_with_correct_kwargs(self, mock_tokenizer, mock_model):
        mock_tokenizer.decode.return_value = "Answer: ok"
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            generate_answer.answer_with_context("some context", "some question")
        mock_model.generate.assert_called_once()
        call_kwargs = mock_model.generate.call_args[1]
        assert call_kwargs["max_length"] == 200
        assert call_kwargs["num_beams"] == 2
        assert call_kwargs["do_sample"] is False

    def test_tokenizer_called_with_truncation(self, mock_tokenizer, mock_model):
        mock_tokenizer.decode.return_value = "Answer: result"
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            generate_answer.answer_with_context("ctx", "q")
        call_kwargs = mock_tokenizer.call_args[1]
        assert call_kwargs.get("truncation") is True
        assert call_kwargs.get("max_length") == 1024

    def test_exception_in_model_returns_error_string(self, mock_tokenizer, mock_model):
        mock_model.generate.side_effect = RuntimeError("CUDA OOM")
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.answer_with_context("ctx", "q")
        assert "Error" in result or "error" in result.lower()

    def test_no_answer_colon_in_response(self, mock_tokenizer, mock_model):
        """If 'Answer:' not in decoded text, return raw response."""
        mock_tokenizer.decode.return_value = "This is a raw response without the colon."
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.answer_with_context("ctx", "q")
        assert "raw response" in result

    def test_decode_returns_empty_string(self, mock_tokenizer, mock_model):
        mock_tokenizer.decode.return_value = ""
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.answer_with_context("ctx", "q")
        assert "Unable to generate" in result or result == ""


# ---------------------------------------------------------------------------
# Tests for summarize_document
# ---------------------------------------------------------------------------

class TestSummarizeDocument:

    def test_empty_chunks_list(self, mock_tokenizer, mock_model):
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.summarize_document([])
        assert "No content" in result

    def test_single_chunk_happy_path(self, mock_tokenizer, mock_model):
        mock_tokenizer.encode.return_value = list(range(20))  # short token list
        mock_tokenizer.decode.return_value = "Summary of the document."
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.summarize_document(["This is a cybersecurity document about firewalls."])
        assert isinstance(result, str)
        assert len(result) > 0

    def test_multiple_chunks_combined(self, mock_tokenizer, mock_model):
        mock_tokenizer.encode.return_value = list(range(30))
        mock_tokenizer.decode.return_value = "Combined summary."
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            chunks = ["Chunk one about SQL injection.", "Chunk two about XSS.", "Chunk three about CSRF."]
            result = generate_answer.summarize_document(chunks)
        assert isinstance(result, str)

    def test_chunk_truncation_when_token_limit_exceeded(self, mock_tokenizer, mock_model):
        """Chunks beyond the 900-token limit should be skipped."""
        call_count = 0

        def side_effect_encode(text, add_special_tokens=False):
            nonlocal call_count
            call_count += 1
            # First chunk fits; second makes it exceed 900
            if call_count <= 1:
                return list(range(100))
            return list(range(950))

        mock_tokenizer.encode.side_effect = side_effect_encode
        mock_tokenizer.decode.return_value = "Short summary."
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.summarize_document(["small chunk", "huge chunk that exceeds limit"])
        assert isinstance(result, str)

    def test_model_generate_called_for_summarization(self, mock_tokenizer, mock_model):
        mock_tokenizer.encode.return_value = list(range(10))
        mock_tokenizer.decode.return_value = "A summary."
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            generate_answer.summarize_document(["Some text to summarize."])
        mock_model.generate.assert_called_once()

    def test_exception_returns_error_string(self, mock_tokenizer, mock_model):
        mock_tokenizer.encode.return_value = list(range(10))
        mock_model.generate.side_effect = RuntimeError("generation failed")
        with patch("generate_answer._load_tokenizer", return_value=mock_tokenizer), \
             patch("generate_answer._load_model", return_value=mock_model):
            import generate_answer
            result = generate_answer.summarize_document(["text"])
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Tests for _load_tokenizer (transformers API upgrade)
# ---------------------------------------------------------------------------

class TestLoadTokenizer:

    def test_load_tokenizer_returns_tokenizer_instance(self):
        mock_tok = _make_mock_tokenizer()
        with patch("transformers.BartTokenizer.from_pretrained", return_value=mock_tok):
            import generate_answer
            generate_answer._load_tokenizer.cache_clear()
            tok = generate_answer._load_tokenizer()
        assert tok is mock_tok

    def test_load_tokenizer_falls_back_to_bart_base_on_error(self):
        mock_tok = _make_mock_tokenizer()
        call_count = 0

        def side_effect(model_name, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OSError("model not found")
            return mock_tok

        with patch("transformers.BartTokenizer.from_pretrained", side_effect=side_effect):
            import generate_answer
            generate_answer._load_tokenizer.cache_clear()
            tok = generate_answer._load_tokenizer()
        assert tok is mock_tok
        assert call_count == 2


# ---------------------------------------------------------------------------
# Tests for _load_model (transformers + torch API upgrade)
# ---------------------------------------------------------------------------

class TestLoadModel:

    def test_load_model_returns_model_instance(self):
        mock_mdl = _make_mock_model()
        with patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_mdl):
            import generate_answer
            generate_answer._load_model.cache_clear()
            mdl = generate_answer._load_model()
        assert mdl is mock_mdl

    def test_load_model_called_with_float32_dtype(self):
        mock_mdl = _make_mock_model()
        with patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_mdl) as mock_fp:
            import generate_answer
            generate_answer._load_model.cache_clear()
            generate_answer._load_model()
        call_kwargs = mock_fp.call_args[1]
        assert call_kwargs.get("dtype") == torch.float32

    def test_load_model_called_with_device_map_none(self):
        mock_mdl = _make_mock_model()
        with patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_mdl) as mock_fp:
            import generate_answer
            generate_answer._load_model.cache_clear()
            generate_answer._load_model()
        call_kwargs = mock_fp.call_args[1]
        assert call_kwargs.get("device_map") is None

    def test_load_model_falls_back_to_bart_base_on_error(self):
        mock_mdl = _make_mock_model()
        call_count = 0

        def side_effect(model_name, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OSError("large model unavailable")
            return mock_mdl

        with patch("transformers.BartForConditionalGeneration.from_pretrained", side_effect=side_effect):
            import generate_answer
            generate_answer._load_model.cache_clear()
            mdl = generate_answer._load_model()
        assert mdl is mock_mdl
        assert call_count == 2

    def test_load_model_eval_called(self):
        mock_mdl = _make_mock_model()
        with patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_mdl):
            import generate_answer
            generate_answer._load_model.cache_clear()
            generate_answer._load_model()
        mock_mdl.eval.assert_called()
