"""최신 뉴스 불러오기 (구글 뉴스 RSS).

- 기업 뉴스: 기업명으로 검색
- 업계 뉴스: 산업·직무 키워드로 검색
- 사회 이슈: 국내 주요 뉴스 헤드라인

기사 본문은 가져오지 않고 제목·언론사·날짜·링크만 사용합니다. (원문은 링크로 확인)
인터넷 연결이 없거나 차단되면 NewsError를 내며, 화면에서는 샘플 뉴스로 체험할 수 있습니다.
"""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote

from schemas import NewsItem

SEARCH_URL = "https://news.google.com/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"
NATION_URL = "https://news.google.com/rss/headlines/section/topic/NATION?hl=ko&gl=KR&ceid=KR:ko"
SAMPLE_PATH = Path(__file__).resolve().parent / "sample_data" / "sample_news.json"


class NewsError(Exception):
    pass


def _get(url: str, timeout: float = 10) -> str:
    import requests
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (AI-Job-Agent)"})
        r.raise_for_status()
        return r.text
    except requests.RequestException as e:
        raise NewsError(f"뉴스를 불러오지 못했습니다 ({type(e).__name__}). 인터넷 연결을 확인하세요.") from e


def parse_rss(xml_text: str, kind: str, query: str = "", limit: int = 8, max_age_days: int = 60) -> list[NewsItem]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise NewsError("뉴스 데이터 형식을 읽을 수 없습니다.") from e
    now = datetime.now(timezone.utc)
    items, seen = [], set()
    for it in root.iter("item"):
        raw_title = (it.findtext("title") or "").strip()
        source = (it.findtext("source") or "").strip()
        title = raw_title
        if source and raw_title.endswith(f" - {source}"):
            title = raw_title[: -len(source) - 3].strip()
        elif " - " in raw_title and not source:
            title, source = raw_title.rsplit(" - ", 1)
        key = re.sub(r"\W+", "", title)
        if not title or key in seen:
            continue
        published = ""
        try:
            dt = parsedate_to_datetime(it.findtext("pubDate") or "")
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if now - dt > timedelta(days=max_age_days):
                continue
            published = dt.astimezone(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
        seen.add(key)
        nid = kind[0] + hashlib.sha1(title.encode()).hexdigest()[:6]
        items.append(NewsItem(id=nid, kind=kind, title=title, source=source, published=published,
                              link=(it.findtext("link") or "").strip(), query=query))
        if len(items) >= limit:
            break
    items.sort(key=lambda x: x.published, reverse=True)
    return items


def fetch_search(query: str, kind: str, limit: int = 8) -> list[NewsItem]:
    return parse_rss(_get(SEARCH_URL.format(q=quote(query + " when:30d"))), kind, query, limit)


def fetch_social(limit: int = 10) -> list[NewsItem]:
    return parse_rss(_get(NATION_URL), "사회", "국내 주요 뉴스", limit, max_age_days=7)


def fetch_all(company: str, industry_query: str) -> tuple[list[NewsItem], list[str]]:
    """세 종류를 모두 시도하고, 실패한 종류는 오류 메시지로 돌려준다."""
    items, errors = [], []
    jobs = []
    if company:
        jobs.append(("기업", lambda: fetch_search(f'"{company}"', "기업")))
    if industry_query:
        jobs.append(("업계", lambda: fetch_search(industry_query, "업계")))
    jobs.append(("사회", lambda: fetch_social()))
    for name, fn in jobs:
        try:
            got = fn()
            items += got
            if not got and name == "기업":
                errors.append(f"'{company}' 관련 최근 30일 뉴스가 없습니다.")
        except NewsError as e:
            errors.append(f"{name} 뉴스: {e}")
    return items, errors


def load_sample() -> list[NewsItem]:
    data = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    return [NewsItem(**x) for x in data]
