"""
Tests for src/extract_text.py
Covers pdf_to_text and process_all_pdfs functions with mocked fitz/PyMuPDF.
"""
import os
import sys
import types
import pytest
from unittest.mock import MagicMock, patch, mock_open, call

# ---------------------------------------------------------------------------
# Ensure src/ is on the path
# ---------------------------------------------------------------------------
SRC_DIR = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, os.path.abspath(SRC_DIR))


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_fitz_doc(pages_text):
    """Return a minimal fitz.Document-like mock."""
    doc = MagicMock()
    page_mocks = []
    for text in pages_text:
        page = MagicMock()
        page.get_text.return_value = text
        page_mocks.append(page)
    doc.__iter__ = MagicMock(return_value=iter(page_mocks))
    return doc


# ---------------------------------------------------------------------------
# Tests for pdf_to_text
# ---------------------------------------------------------------------------

class TestPdfToText:
    def test_single_page(self, tmp_path):
        pdf_file = str(tmp_path / "test.pdf")
        txt_file = str(tmp_path / "test.txt")

        mock_doc = _make_fitz_doc(["Hello world\n"])

        with patch("fitz.open", return_value=mock_doc) as mock_fitz:
            import extract_text
            extract_text.pdf_to_text(pdf_file, txt_file)
            mock_fitz.assert_called_once_with(pdf_file)

        assert os.path.exists(txt_file)
        assert open(txt_file, encoding="utf-8").read() == "Hello world\n"

    def test_multi_page(self, tmp_path):
        pdf_file = str(tmp_path / "multi.pdf")
        txt_file = str(tmp_path / "multi.txt")

        mock_doc = _make_fitz_doc(["Page one. ", "Page two. ", "Page three."])

        with patch("fitz.open", return_value=mock_doc):
            import extract_text
            extract_text.pdf_to_text(pdf_file, txt_file)

        content = open(txt_file, encoding="utf-8").read()
        assert "Page one." in content
        assert "Page two." in content
        assert "Page three." in content

    def test_empty_pdf(self, tmp_path):
        pdf_file = str(tmp_path / "empty.pdf")
        txt_file = str(tmp_path / "empty.txt")

        mock_doc = _make_fitz_doc([])

        with patch("fitz.open", return_value=mock_doc):
            import extract_text
            extract_text.pdf_to_text(pdf_file, txt_file)

        assert open(txt_file, encoding="utf-8").read() == ""

    def test_output_encoding_is_utf8(self, tmp_path):
        pdf_file = str(tmp_path / "utf8.pdf")
        txt_file = str(tmp_path / "utf8.txt")

        unicode_text = "Ünïcödé têxt 中文\n"
        mock_doc = _make_fitz_doc([unicode_text])

        with patch("fitz.open", return_value=mock_doc):
            import extract_text
            extract_text.pdf_to_text(pdf_file, txt_file)

        content = open(txt_file, encoding="utf-8").read()
        assert unicode_text in content


# ---------------------------------------------------------------------------
# Tests for process_all_pdfs
# ---------------------------------------------------------------------------

class TestProcessAllPdfs:
    def test_processes_pdf_files(self, tmp_path, monkeypatch):
        import extract_text

        raw_dir = tmp_path / "raw_pdfs"
        text_dir = tmp_path / "processed_texts"
        raw_dir.mkdir()
        text_dir.mkdir()

        # Simulate two PDF files in raw_dir
        (raw_dir / "doc1.pdf").write_bytes(b"%PDF fake")
        (raw_dir / "doc2.pdf").write_bytes(b"%PDF fake")
        (raw_dir / "readme.txt").write_text("ignore me")

        monkeypatch.setattr(extract_text, "RAW_DIR", str(raw_dir))
        monkeypatch.setattr(extract_text, "TEXT_DIR", str(text_dir))

        mock_doc = _make_fitz_doc(["Some content"])
        converted = []

        def fake_pdf_to_text(pdf_path, txt_path):
            converted.append((pdf_path, txt_path))
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("Some content")

        monkeypatch.setattr(extract_text, "pdf_to_text", fake_pdf_to_text)

        extract_text.process_all_pdfs()

        assert len(converted) == 2
        pdf_names = {os.path.basename(p) for p, _ in converted}
        assert "doc1.pdf" in pdf_names
        assert "doc2.pdf" in pdf_names

    def test_ignores_non_pdf_files(self, tmp_path, monkeypatch):
        import extract_text

        raw_dir = tmp_path / "raw_pdfs"
        text_dir = tmp_path / "processed_texts"
        raw_dir.mkdir()
        text_dir.mkdir()

        (raw_dir / "notes.txt").write_text("not a pdf")
        (raw_dir / "image.png").write_bytes(b"\x89PNG")

        monkeypatch.setattr(extract_text, "RAW_DIR", str(raw_dir))
        monkeypatch.setattr(extract_text, "TEXT_DIR", str(text_dir))

        converted = []
        monkeypatch.setattr(
            extract_text,
            "pdf_to_text",
            lambda pdf_path, txt_path: converted.append(pdf_path),
        )

        extract_text.process_all_pdfs()
        assert converted == []

    def test_txt_filename_derived_from_pdf_name(self, tmp_path, monkeypatch):
        import extract_text

        raw_dir = tmp_path / "raw_pdfs"
        text_dir = tmp_path / "processed_texts"
        raw_dir.mkdir()
        text_dir.mkdir()

        (raw_dir / "report.pdf").write_bytes(b"%PDF fake")

        monkeypatch.setattr(extract_text, "RAW_DIR", str(raw_dir))
        monkeypatch.setattr(extract_text, "TEXT_DIR", str(text_dir))

        captured = {}
        monkeypatch.setattr(
            extract_text,
            "pdf_to_text",
            lambda pdf_path, txt_path: captured.update({"txt": txt_path}),
        )

        extract_text.process_all_pdfs()
        assert captured["txt"].endswith("report.txt")
