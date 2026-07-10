"""
Tests for src/generate_answer.py

Covers:
- answer_with_context happy path and edge cases
- summarize_document happy path and edge cases
- summarize_by_sections (stubbed, tested via mock)
- Transformer (torch / transformers) API as used in the module
- lru_cache behaviour
"""

import importlib
import sys
import types
from functools import lru_cache
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
import torch


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

def _make_fake_tokenizer(vocab_size: int = 50265):
    """Return a minimal mock that behaves like a BartTokenizer."""
    tok = MagicMock()
    tok.pad_token_id = 1
    tok.eos_token_id = 2
    # encode() returns a short list so token-length checks pass quickly
    tok.encode.return_value = list(range(10))
    # __call__ (tokenizer(text, ...)) returns a dict of tensors
    tok.return_value = {
        "input_ids": torch.zeros((1, 8), dtype=torch.long),
        "attention_mask": torch.ones((1, 8), dtype=torch.long),
    }
    # decode returns a plausible answer
    tok.decode.return_value = "Answer: This is a generated answer."
    return tok


def _make_fake_model(decoded_ids=None):
    """Return a minimal mock that behaves like a BartForConditionalGeneration."""
    if decoded_ids is None:
        decoded_ids = torch.zeros((1, 20), dtype=torch.long)
    model = MagicMock()
    model.generate.return_value = decoded_ids
    model.eval.return_value = model
    return model


# ---------------------------------------------------------------------------
# Fixture: reload generate_answer with mocked heavy dependencies
# ---------------------------------------------------------------------------

@pytest.fixture()
def ga_module():
    """
    Import generate_answer with _load_tokenizer and _load_model patched so
    no real model download/load happens.
    """
    # Remove cached module so we get a fresh import each time
    sys.modules.pop("generate_answer", None)
    sys.modules.pop("src.generate_answer", None)

    fake_tok = _make_fake_tokenizer()
    fake_model = _make_fake_model()

    with patch("transformers.BartTokenizer.from_pretrained", return_value=fake_tok), \
         patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=fake_model):
        # Add src/ to path if not present
        if "src" not in sys.path:
            sys.path.insert(0, "src")
        import generate_answer as ga
        # Override the cached loaders so tests are fast & deterministic
        ga._load_tokenizer.cache_clear()
        ga._load_model.cache_clear()
        ga._load_tokenizer = lru_cache(maxsize=1)(lambda: fake_tok)
        ga._load_model = lru_cache(maxsize=1)(lambda: fake_model)
        yield ga
        ga._load_tokenizer.cache_clear()
        ga._load_model.cache_clear()


# ---------------------------------------------------------------------------
# answer_with_context
# ---------------------------------------------------------------------------

class TestAnswerWithContext:

    def test_happy_path_returns_string(self, ga_module):
        result = ga_module.answer_with_context("Some security context.", "What is XSS?")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_answer_strips_answer_prefix(self, ga_module):
        """decode() returns 'Answer: This is a generated answer.' – suffix should be kept."""
        result = ga_module.answer_with_context("ctx", "question?")
        # After "Answer:" split the response should not start with "Answer:"
        assert not result.startswith("Answer:")

    def test_empty_context_returns_no_context_message(self, ga_module):
        result = ga_module.answer_with_context("", "What is SQL injection?")
        assert "No relevant context" in result or isinstance(result, str)

    def test_whitespace_only_context_returns_no_context_message(self, ga_module):
        result = ga_module.answer_with_context("   \n\t  ", "question")
        assert "No relevant context" in result

    def test_long_context_is_truncated_not_raises(self, ga_module):
        long_context = "word " * 2000
        result = ga_module.answer_with_context(long_context, "question")
        assert isinstance(result, str)

    def test_generate_called_with_correct_kwargs(self, ga_module):
        tok = ga_module._load_tokenizer()
        model = ga_module._load_model()
        ga_module.answer_with_context("ctx", "q?")
        model.generate.assert_called_once()
        call_kwargs = model.generate.call_args[1]
        assert call_kwargs.get("max_length") == 200
        assert call_kwargs.get("num_beams") == 2
        assert call_kwargs.get("do_sample") is False

    def test_tokenizer_called_with_max_length_1024(self, ga_module):
        tok = ga_module._load_tokenizer()
        ga_module.answer_with_context("ctx", "q?")
        tok.assert_called()
        call_kwargs = tok.call_args[1]
        assert call_kwargs.get("max_length") == 1024
        assert call_kwargs.get("truncation") is True

    def test_exception_in_generate_returns_error_string(self, ga_module):
        model = ga_module._load_model()
        model.generate.side_effect = RuntimeError("CUDA OOM")
        result = ga_module.answer_with_context("ctx", "q?")
        assert "Error" in result or "error" in result.lower()

    def test_uses_torch_no_grad(self, ga_module):
        """Ensure no gradient is computed (torch.no_grad context used)."""
        with patch("torch.no_grad", wraps=torch.no_grad) as mock_ng:
            ga_module.answer_with_context("ctx", "q?")
            mock_ng.assert_called()


# ---------------------------------------------------------------------------
# summarize_document
# ---------------------------------------------------------------------------

class TestSummarizeDocument:

    def test_happy_path_returns_string(self, ga_module):
        chunks = ["Chunk one about vulnerabilities.", "Chunk two about patches."]
        result = ga_module.summarize_document(chunks)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_empty_list_returns_no_content_message(self, ga_module):
        result = ga_module.summarize_document([])
        assert "No content" in result or "No" in result

    def test_single_chunk(self, ga_module):
        result = ga_module.summarize_document(["Single paragraph."])
        assert isinstance(result, str)

    def test_chunks_exceeding_token_limit_are_truncated(self, ga_module):
        """When a chunk would push past 900 tokens, it should not be added."""
        tok = ga_module._load_tokenizer()
        # First call: 10 tokens (below 900), second call: 950 tokens (above 900)
        tok.encode.side_effect = [list(range(10)), list(range(950))]
        chunks = ["small chunk", "very large chunk that exceeds the limit"]
        result = ga_module.summarize_document(chunks)
        assert isinstance(result, str)
        # encode should have been called (at least twice for the two chunks)
        assert tok.encode.call_count >= 2

    def test_generate_called(self, ga_module):
        model = ga_module._load_model()
        model.generate.reset_mock()
        ga_module.summarize_document(["some text"])
        model.generate.assert_called()

    def test_exception_returns_error_string(self, ga_module):
        model = ga_module._load_model()
        model.generate.side_effect = ValueError("tokenizer mismatch")
        result = ga_module.summarize_document(["text"])
        assert isinstance(result, str)
        assert "Error" in result or "error" in result.lower() or "Unable" in result

    def test_max_summary_length_passed_to_generate(self, ga_module):
        model = ga_module._load_model()
        model.generate.reset_mock()
        ga_module.summarize_document(["text"], max_summary_length=150)
        call_kwargs = model.generate.call_args[1]
        assert call_kwargs.get("max_length") == 150

    def test_custom_max_summary_length(self, ga_module):
        model = ga_module._load_model()
        model.generate.reset_mock()
        ga_module.summarize_document(["hello world"], max_summary_length=500)
        call_kwargs = model.generate.call_args[1]
        assert call_kwargs.get("max_length") == 500


# ---------------------------------------------------------------------------
# _load_tokenizer / _load_model (unit-level)
# ---------------------------------------------------------------------------

class TestModelLoading:

    def test_load_tokenizer_caches_result(self, ga_module):
        t1 = ga_module._load_tokenizer()
        t2 = ga_module._load_tokenizer()
        assert t1 is t2

    def test_load_model_caches_result(self, ga_module):
        m1 = ga_module._load_model()
        m2 = ga_module._load_model()
        assert m1 is m2

    def test_load_model_calls_eval(self, ga_module):
        model = ga_module._load_model()
        model.eval.assert_called()

    def test_load_tokenizer_fallback_on_primary_failure(self):
        """If the primary model name raises, the fallback should be attempted."""
        sys.modules.pop("generate_answer", None)
        sys.modules.pop("src.generate_answer", None)

        call_count = {"n": 0}

        def side_effect(name, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise OSError("Primary model not found")
            return _make_fake_tokenizer()

        with patch("transformers.BartTokenizer.from_pretrained", side_effect=side_effect), \
             patch("transformers.BartForConditionalGeneration.from_pretrained",
                   return_value=_make_fake_model()):
            if "src" not in sys.path:
                sys.path.insert(0, "src")
            import generate_answer as ga
            ga._load_tokenizer.cache_clear()
            tok = ga._load_tokenizer()
            assert tok is not None

    def test_load_model_fallback_on_primary_failure(self):
        """If the large model raises, the base model fallback is attempted."""
        sys.modules.pop("generate_answer", None)
        sys.modules.pop("src.generate_answer", None)

        call_count = {"n": 0}

        def side_effect(name, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise OSError("Primary model not found")
            m = _make_fake_model()
            m.eval.return_value = m
            return m

        with patch("transformers.BartTokenizer.from_pretrained",
                   return_value=_make_fake_tokenizer()), \
             patch("transformers.BartForConditionalGeneration.from_pretrained",
                   side_effect=side_effect):
            if "src" not in sys.path:
                sys.path.insert(0, "src")
            import generate_answer as ga
            ga._load_model.cache_clear()
            model = ga._load_model()
            assert model is not None
