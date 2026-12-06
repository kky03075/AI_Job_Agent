"""결과 다운로드 및 문서 추출 테스트."""
import json

import pytest

from doc_loader import ExtractionError, extract_pdf_text, extract_url_text
from mock_llm import MockLLMClient
from pipeline import run_pipeline
from report import to_json, to_markdown


def test_markdown_and_json_export(sample):
    res = run_pipeline("전체 취업 준비 분석", sample, MockLLMClient(), model_name="mock")
    md = to_markdown(res.results, sample.experiences)
    assert "## 1. 채용공고 분석" in md and "## 4. 면접 준비" in md and "합격 가능성" in md
    data = json.loads(to_json(res.results, sample.experiences))
    assert {"posting", "matching", "gap", "interview"} <= set(data)


def test_pdf_extraction_rejects_empty_pdf():
    from pypdf import PdfWriter
    import io
    w = PdfWriter(); w.add_blank_page(200, 200)
    buf = io.BytesIO(); w.write(buf)
    with pytest.raises(ExtractionError):
        extract_pdf_text(buf.getvalue())


def test_url_validation():
    with pytest.raises(ExtractionError):
        extract_url_text("ftp://example.com")
