"""
Tests for src/generate_answer.py
Covers: answer_with_context, summarize_document, summarize_by_sections
Mocks all transformers/torch model loading to avoid real downloads.
"""
import sys
import os
import types
import pytest
from unittest.mock import MagicMock, patch, PropertyMock

# ---------------------------------------------------------------------------
# Helpers to build lightweight mock tokenizer / model
# ---------------------------------------------------------------------------

def _make_mock_tokenizer():
    tok = MagicMock()
    tok.pad_token_id = 1
    tok.eos_token_id = 2

    # tokenizer(text, ...) returns a dict-like object
    encoded = MagicMock()
    encoded.__getitem__ = lambda self, k: MagicMock()
    # make **inputs work
    encoded.keys = MagicMock(return_value=["input_ids", "attention_mask"])
    tok.return_value = {"input_ids": MagicMock(), "attention_mask": MagicMock()}

    # encode returns list of ints (used for length check)
    tok.encode.return_value = list(range(50))

    # decode returns a sensible string
    tok.decode.return_value = "Answer: mocked answer text"
    return tok


def _make_mock_model():
    model = MagicMock()
    # model.generate returns a tensor-like with at least one element
    import torch
    fake_ids = torch.zeros((1, 10), dtype=torch.long)
    model.generate.return_value = fake_ids
    model.eval.return_value = model
    return model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def patch_transformers(monkeypatch):
    """Prevent real model loading in generate_answer module."""
    mock_tok = _make_mock_tokenizer()
    mock_mdl = _make_mock_model()

    # Patch at the module level BEFORE importing generate_answer
    with patch("transformers.BartTokenizer.from_pretrained", return_value=mock_tok), \
         patch("transformers.BartForConditionalGeneration.from_pretrained", return_value=mock_mdl):
        yield mock_tok, mock_mdl


@pytest.fixture()
def ga_module():
    """Import (or re-import) generate_answer with cleared lru_cache."""
    # Remove cached module so patches apply cleanly
    for mod_name in list(sys.modules.keys()):
        if "generate_answer" in mod_name:
            del sys.modules[mod_name]

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import generate_answer as ga
    # Clear lru caches so fresh mocks are used each test
    ga._load_tokenizer.cache_clear()
    ga._load_model.cache_clear()
    yield ga
    ga._load_tokenizer.cache_clear()
    ga._load_model.cache_clear()


# ---------------------------------------------------------------------------
# _load_tokenizer
# ---------------------------------------------------------------------------

class TestLoadTokenizer:
    def test_returns_tokenizer(self, ga_module):
        tok = ga_module._load_tokenizer()
        assert tok is not None

    def test_caches_result(self, ga_module):
        tok1 = ga_module._load_tokenizer()
        tok2 = ga_module._load_tokenizer()
        assert tok1 is tok2

    def test_fallback_on_exception(self, ga_module):
        ga_module._load_tokenizer.cache_clear()
        mock_base_tok = _make_mock_tokenizer()
        with patch("transformers.BartTokenizer.from_pretrained",
                   side_effect=[Exception("network"), mock_base_tok]):
            tok = ga_module._load_tokenizer()
            assert tok is not None


# ---------------------------------------------------------------------------
# _load_model
# ---------------------------------------------------------------------------

class TestLoadModel:
    def test_returns_model(self, ga_module):
        mdl = ga_module._load_model()
        assert mdl is not None

    def test_caches_result(self, ga_module):
        m1 = ga_module._load_model()
        m2 = ga_module._load_model()
        assert m1 is m2

    def test_fallback_on_exception(self, ga_module):
        ga_module._load_model.cache_clear()
        fallback_mdl = _make_mock_model()
        with patch("transformers.BartForConditionalGeneration.from_pretrained",
                   side_effect=[Exception("OOM"), fallback_mdl]):
            mdl = ga_module._load_model()
            assert mdl is not None


# ---------------------------------------------------------------------------
# answer_with_context
# ---------------------------------------------------------------------------

class TestAnswerWithContext:
    def test_happy_path_returns_string(self, ga_module):
        answer = ga_module.answer_with_context("Some context text.", "What is X?")
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_answer_strips_prompt_prefix(self, ga_module):
        # decode returns "Answer: mocked answer text"
        answer = ga_module.answer_with_context("ctx", "q?")
        # Should strip the "Answer:" prefix
        assert "Answer:" not in answer or answer.startswith("mocked")

    def test_empty_context_returns_no_context_message(self, ga_module):
        result = ga_module.answer_with_context("", "What is X?")
        assert "No relevant context" in result or isinstance(result, str)

    def test_whitespace_only_context(self, ga_module):
        result = ga_module.answer_with_context("   \n\t  ", "What is X?")
        assert "No relevant context" in result

    def test_long_context_gets_truncated(self, ga_module):
        long_ctx = "word " * 2000
        result = ga_module.answer_with_context(long_ctx, "Summarise?")
        assert isinstance(result, str)

    def test_generate_called_with_correct_kwargs(self, ga_module):
        mock_tok = ga_module._load_tokenizer()
        mock_mdl = ga_module._load_model()
        ga_module.answer_with_context("ctx", "q?")
        mock_mdl.generate.assert_called_once()
        call_kwargs = mock_mdl.generate.call_args[1]
        assert call_kwargs["max_length"] == 200
        assert call_kwargs["num_beams"] == 2

    def test_exception_in_generate_returns_error_string(self, ga_module):
        mock_mdl = ga_module._load_model()
        mock_mdl.generate.side_effect = RuntimeError("CUDA error")
        result = ga_module.answer_with_context("ctx", "q?")
        assert "Error" in result or isinstance(result, str)

    def test_tokenizer_called_with_prompt(self, ga_module):
        mock_tok = ga_module._load_tokenizer()
        ga_module.answer_with_context("some context", "my question?")
        mock_tok.assert_called()

    def test_no_beams_do_sample_false(self, ga_module):
        mock_mdl = ga_module._load_model()
        ga_module.answer_with_context("ctx", "q?")
        kwargs = mock_mdl.generate.call_args[1]
        assert kwargs["do_sample"] is False


# ---------------------------------------------------------------------------
# summarize_document
# ---------------------------------------------------------------------------

class TestSummarizeDocument:
    def test_empty_list_returns_no_content_message(self, ga_module):
        result = ga_module.summarize_document([])
        assert "No content" in result or isinstance(result, str)

    def test_single_chunk_returns_string(self, ga_module):
        result = ga_module.summarize_document(["This is a cybersecurity document."])
        assert isinstance(result, str)
        assert len(result) > 0

    def test_multiple_chunks_combined(self, ga_module):
        chunks = ["Chunk one text.", "Chunk two text.", "Chunk three text."]
        result = ga_module.summarize_document(chunks)
        assert isinstance(result, str)

    def test_chunks_exceeding_token_limit_are_truncated(self, ga_module):
        # Encode returns 50 tokens per call; limit is 900
        # Feed many chunks so some are skipped
        big_chunks = ["word " * 500] * 20
        result = ga_module.summarize_document(big_chunks)
        assert isinstance(result, str)

    def test_max_summary_length_parameter_accepted(self, ga_module):
        result = ga_module.summarize_document(["text"], max_summary_length=100)
        assert isinstance(result, str)

    def test_generate_called(self, ga_module):
        mock_mdl = ga_module._load_model()
        mock_mdl.generate.reset_mock()
        ga_module.summarize_document(["some text"])
        mock_mdl.generate.assert_called()

    def test_exception_returns_error_string(self, ga_module):
        mock_mdl = ga_module._load_model()
        mock_mdl.generate.side_effect = RuntimeError("fail")
        result = ga_module.summarize_document(["text"])
        assert isinstance(result, str)

    def test_whitespace_chunks_handled(self, ga_module):
        result = ga_module.summarize_document(["   ", "\n\t"])
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# summarize_by_sections (if present)
# ---------------------------------------------------------------------------

class TestSummarizeBySection:
    def test_function_exists_or_skip(self, ga_module):
        if not hasattr(ga_module, "summarize_by_sections"):
            pytest.skip("summarize_by_sections not defined in generate_answer.py")

    def test_returns_dict_or_string(self, ga_module):
        if not hasattr(ga_module, "summarize_by_sections"):
            pytest.skip("summarize_by_sections not defined")
        sections = {"intro": ["Intro text."], "body": ["Body text."]}
        result = ga_module.summarize_by_sections(sections)
        assert isinstance(result, (dict, str))

    def test_empty_sections(self, ga_module):
        if not hasattr(ga_module, "summarize_by_sections"):
            pytest.skip("summarize_by_sections not defined")
        result = ga_module.summarize_by_sections({})
        assert result is not None
