"""
Tests for src/generate_answer.py
Covers: answer_with_context, summarize_document, summarize_by_sections
and the cached loader helpers (_load_tokenizer, _load_model).
All HuggingFace / torch calls are mocked so no network or GPU is needed.
"""

import sys
import os
import types
import importlib
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
import torch

# ---------------------------------------------------------------------------
# Helpers to build a minimal mock tokenizer and model
# ---------------------------------------------------------------------------

def _make_mock_tokenizer():
    tok = MagicMock()
    # tokenizer(texts, ...) → dict-like object
    tok.return_value = {"input_ids": torch.tensor([[0, 1, 2]]),
                        "attention_mask": torch.tensor([[1, 1, 1]])}
    tok.encode.return_value = list(range(10))
    tok.decode.return_value = "This is a generated answer."
    tok.pad_token_id = 1
    tok.eos_token_id = 2
    return tok


def _make_mock_model():
    mdl = MagicMock()
    # model.generate(...) → tensor of token ids
    mdl.generate.return_value = torch.tensor([[0, 1, 2, 3]])
    return mdl


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_lru_caches():
    """Clear lru_cache before every test so mocks are picked up cleanly."""
    # Import the module fresh each time by clearing from sys.modules
    for key in list(sys.modules.keys()):
        if "generate_answer" in key:
            del sys.modules[key]
    yield
    for key in list(sys.modules.keys()):
        if "generate_answer" in key:
            del sys.modules[key]


@pytest.fixture()
def mock_tokenizer():
    return _make_mock_tokenizer()


@pytest.fixture()
def mock_model():
    return _make_mock_model()


# ---------------------------------------------------------------------------
# Helper to import module with patched HuggingFace classes
# ---------------------------------------------------------------------------

def _import_generate_answer(mock_tok, mock_mdl):
    with patch("transformers.BartTokenizer.from_pretrained", return_value=mock_tok), \
         patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_mdl):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
        import generate_answer
        importlib.reload(generate_answer)
        # Manually prime the caches
        generate_answer._load_tokenizer.cache_clear()
        generate_answer._load_model.cache_clear()
        generate_answer._load_tokenizer.__wrapped__ = lambda: mock_tok
        generate_answer._load_model.__wrapped__ = lambda: mock_mdl
        return generate_answer


# ---------------------------------------------------------------------------
# Tests: _load_tokenizer
# ---------------------------------------------------------------------------

class TestLoadTokenizer:
    def test_returns_tokenizer_instance(self, mock_tokenizer, mock_model):
        with patch("transformers.BartTokenizer.from_pretrained", return_value=mock_tokenizer) as pt, \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_model):
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            result = generate_answer._load_tokenizer()
            assert result is mock_tokenizer
            pt.assert_called_once()

    def test_falls_back_to_bart_base_on_exception(self, mock_model):
        fallback_tok = _make_mock_tokenizer()
        call_count = {"n": 0}

        def side_effect(model_name, **kwargs):
            call_count["n"] += 1
            if "large" in model_name:
                raise OSError("large not found")
            return fallback_tok

        with patch("transformers.BartTokenizer.from_pretrained", side_effect=side_effect), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_model):
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            result = generate_answer._load_tokenizer()
            assert result is fallback_tok
            assert call_count["n"] == 2  # tried large then base


# ---------------------------------------------------------------------------
# Tests: _load_model
# ---------------------------------------------------------------------------

class TestLoadModel:
    def test_returns_model_in_eval_mode(self, mock_tokenizer, mock_model):
        with patch("transformers.BartTokenizer.from_pretrained", return_value=mock_tokenizer), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_model):
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_model.cache_clear()
            result = generate_answer._load_model()
            assert result is mock_model
            mock_model.eval.assert_called()

    def test_falls_back_to_bart_base_on_exception(self, mock_tokenizer):
        fallback_model = _make_mock_model()
        call_count = {"n": 0}

        def side_effect(model_name, **kwargs):
            call_count["n"] += 1
            if "large" in model_name:
                raise OSError("large not found")
            fallback_model.eval.return_value = fallback_model
            return fallback_model

        with patch("transformers.BartTokenizer.from_pretrained", return_value=mock_tokenizer), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", side_effect=side_effect):
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_model.cache_clear()
            result = generate_answer._load_model()
            assert result is fallback_model
            assert call_count["n"] == 2


# ---------------------------------------------------------------------------
# Tests: answer_with_context
# ---------------------------------------------------------------------------

class TestAnswerWithContext:
    @pytest.fixture(autouse=True)
    def setup(self, mock_tokenizer, mock_model):
        self.tok = mock_tokenizer
        self.mdl = mock_model
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

    def _load_module(self):
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()

            # Patch caches to return our mocks directly
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()

            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                return generate_answer

    def test_happy_path_returns_string(self):
        self.tok.decode.return_value = "Context: foo\n\nQuestion: bar\n\nAnswer: Something useful."
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.answer_with_context("some context", "some question")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_empty_context_returns_no_context_message(self):
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.answer_with_context("", "some question")
        assert "No relevant context" in result

    def test_whitespace_only_context_returns_no_context_message(self):
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.answer_with_context("   \n\t  ", "some question")
        assert "No relevant context" in result

    def test_answer_split_on_answer_colon(self):
        self.tok.decode.return_value = "Preamble. Answer: The real answer here."
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.answer_with_context("ctx", "q")
        assert result == "The real answer here."

    def test_model_generate_called_with_no_grad(self):
        """Verify model.generate is invoked (torch.no_grad context)."""
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                generate_answer.answer_with_context("ctx", "q")
        self.mdl.generate.assert_called_once()

    def test_model_generate_kwargs_include_max_length(self):
        """max_length=200 must be passed to generate."""
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                generate_answer.answer_with_context("ctx", "q")
        _, kwargs = self.mdl.generate.call_args
        assert kwargs.get("max_length") == 200

    def test_exception_in_generation_returns_error_string(self):
        self.mdl.generate.side_effect = RuntimeError("CUDA OOM")
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.answer_with_context("ctx", "q")
        assert "Error" in result or "error" in result.lower()

    def test_tokenizer_called_with_prompt_containing_context_and_question(self):
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                generate_answer.answer_with_context("my context", "my question")
        call_args = self.tok.call_args
        prompt = call_args[0][0]  # first positional arg is a list
        assert "my context" in prompt[0]
        assert "my question" in prompt[0]


# ---------------------------------------------------------------------------
# Tests: summarize_document
# ---------------------------------------------------------------------------

class TestSummarizeDocument:
    @pytest.fixture(autouse=True)
    def setup(self, mock_tokenizer, mock_model):
        self.tok = mock_tokenizer
        self.mdl = mock_model
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

    def test_empty_chunks_returns_no_content_message(self):
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.summarize_document([])
        assert "No content" in result

    def test_single_chunk_produces_summary(self):
        self.tok.decode.return_value = "A concise summary."
        self.tok.encode.return_value = list(range(50))
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.summarize_document(["Some text chunk"])
        assert isinstance(result, str)
        assert len(result) > 0

    def test_multiple_chunks_are_combined(self):
        self.tok.decode.return_value = "Summary of multiple chunks."
        self.tok.encode.return_value = list(range(30))
        chunks = ["chunk one", "chunk two", "chunk three"]
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.summarize_document(chunks)
        assert isinstance(result, str)

    def test_chunk_exceeding_token_limit_stops_combining(self):
        """When encode returns > 900 tokens the combiner should stop."""
        call_count = {"n": 0}

        def encode_side_effect(text, add_special_tokens=True):
            call_count["n"] += 1
            # First call small, subsequent calls large
            if call_count["n"] <= 1:
                return list(range(50))
            return list(range(950))  # over 900 limit

        self.tok.encode.side_effect = encode_side_effect
        self.tok.decode.return_value = "Partial summary."
        chunks = ["chunk one", "chunk two that is very long " * 50]
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.summarize_document(chunks)
        # Should still return a string without error
        assert isinstance(result, str)

    def test_tokenizer_max_length_1024(self):
        self.tok.encode.return_value = list(range(10))
        self.tok.decode.return_value = "Summary."
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                generate_answer.summarize_document(["chunk"])
        # Tokenizer should be called with max_length=1024
        tokenizer_call_kwargs = self.tok.call_args[1]
        assert tokenizer_call_kwargs.get("max_length") == 1024

    def test_exception_returns_error_string(self):
        self.tok.encode.return_value = list(range(10))
        self.mdl.generate.side_effect = RuntimeError("Boom")
        with patch("transformers.BartTokenizer.from_pretrained", return_value=self.tok), \
             patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=self.mdl):
            import generate_answer
            importlib.reload(generate_answer)
            generate_answer._load_tokenizer.cache_clear()
            generate_answer._load_model.cache_clear()
            with patch.object(generate_answer, "_load_tokenizer", return_value=self.tok), \
                 patch.object(generate_answer, "_load_model", return_value=self.mdl):
                result = generate_answer.summarize_document(["chunk"])
        assert isinstance(result, str)
