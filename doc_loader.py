"""채용공고 URL / PDF 텍스트 추출 (확장 기능).

추출에 성공하고 내용이 충분할 때만 텍스트를 돌려주며, 실패하면 ExtractionError를 냅니다.
화면에서는 추출 결과를 사용자에게 먼저 보여 주고, 사용자가 확인한 경우에만 공고 본문으로 사용합니다.
"""
from __future__ import annotations

import io
import re

MIN_CHARS = 100
MAX_CHARS = 20000  # 지나치게 긴 텍스트는 잘라서 API 비용·오류를 방지


class ExtractionError(Exception):
    pass


def _clean(text: str) -> str:
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()[:MAX_CHARS]


def extract_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:
        raise ExtractionError(f"PDF를 읽을 수 없습니다: {type(e).__name__}") from e
    text = _clean(text)
    if len(text) < MIN_CHARS:
        raise ExtractionError("PDF에서 텍스트를 충분히 추출하지 못했습니다. 이미지로 된 PDF일 수 있으니 내용을 직접 붙여넣어 주세요.")
    return text


def extract_url_text(url: str, timeout: float = 10) -> str:
    import requests
    from bs4 import BeautifulSoup

    if not re.match(r"^https?://", url.strip()):
        raise ExtractionError("http:// 또는 https://로 시작하는 주소를 입력해 주세요.")
    try:
        resp = requests.get(url.strip(), timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (AI-Job-Agent)"})
        resp.raise_for_status()
    except requests.RequestException as e:
        raise ExtractionError(f"페이지를 불러오지 못했습니다: {type(e).__name__}") from e
    if "html" not in resp.headers.get("Content-Type", "html"):
        raise ExtractionError("HTML 페이지가 아닙니다.")
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
        tag.decompose()
    text = _clean(soup.get_text("\n"))
    if len(text) < MIN_CHARS:
        raise ExtractionError("페이지에서 공고 본문을 찾지 못했습니다. 로그인이 필요하거나 자바스크립트로 그려지는 페이지일 수 있습니다. "
                              "공고 내용을 복사해 직접 붙여넣어 주세요.")
    return text
