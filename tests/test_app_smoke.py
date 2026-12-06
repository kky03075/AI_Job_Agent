"""Streamlit 화면 동작 테스트 (AppTest, 데모 모드)."""
import os

import pytest
from conftest import ROOT


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "ui.db"))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.chdir(ROOT)
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    st.cache_resource.clear()
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)


def _btn(at, label):
    return next(b for b in at.button if b.label == label)


def test_full_flow_in_ui(app):
    at = app.run()
    assert not at.exception
    _btn(at, "사기업 샘플").click().run()
    _btn(at, "분석 시작").click().run()
    assert not at.exception and not at.error
    assert set(at.session_state["results"]) == {"posting", "matching", "gap", "interview"}
    for page in ["채용공고 분석", "나의 경험 라이브러리", "AI 분석 결과", "면접 준비", "홈 · 취업 목표"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
    assert at.session_state["pf_desired_job"] == "백엔드 개발"     # 화면 이동 후에도 입력 유지


def test_analysis_without_posting_shows_guidance(app):
    at = app.run()
    _btn(at, "분석 시작").click().run()
    assert any("채용공고" in w.value for w in at.warning)
    assert not at.session_state["results"]


def test_public_sample_flow(app):
    at = app.run()
    _btn(at, "공기업 샘플").click().run()
    _btn(at, "분석 시작").click().run()
    assert not at.exception and not at.error
    p = at.session_state["results"]["posting"]
    assert p.org_type == "공기업·공공기관" and p.screening.found
    iv = at.session_state["results"]["interview"]
    assert set(iv.formats_used) == {"PT 면접", "토론 면접", "개별 면접"}
    at.sidebar.radio[0].set_value("AI 분석 결과").run()
    assert not at.exception
    assert any("서류 가산점 9점" in m.value for m in at.markdown)   # 전기산업기사 6 + 한국사 2급 2 + TOEIC 780 1
    # 체크박스로 '전기기사'를 보유한 것으로 고치면 점수가 바로 다시 계산된다
    next(c for c in at.checkbox if c.label.startswith("전기기사 ·")).check().run()
    assert any("서류 가산점 13점" in m.value for m in at.markdown)
    at.sidebar.radio[0].set_value("면접 준비").run()
    assert not at.exception
    # 사기업 샘플로 바꾸면 공기업 샘플 경험은 정리된다
    at.sidebar.radio[0].set_value("홈 · 취업 목표").run()
    _btn(at, "사기업 샘플").click().run()
    assert not at.exception


def test_cutoff_and_research_pages(app):
    at = app.run()
    _btn(at, "공기업 샘플").click().run()
    _btn(at, "분석 시작").click().run()
    at.sidebar.radio[0].set_value("AI 분석 결과").run()
    at.number_input(key="cut_value").set_value(12.0).run()
    assert not at.exception
    assert any("합격선까지 3점, 안정권까지 5점" in m.value for m in at.markdown)
    at.sidebar.radio[0].set_value("기업 리서치").run()
    assert not at.exception
    _btn(at, "샘플 뉴스로 체험").click().run()
    _btn(at, "인재상 가이드 · 이슈 브리핑 만들기").click().run()
    assert not at.exception and not at.error
    assert at.session_state["research"].issues
    at.sidebar.radio[0].set_value("면접 준비").run()
    assert any("최신 이슈" in c.value for c in at.caption)
    # 합격선은 기업별로 저장되어 다시 열어도 유지
    at.sidebar.radio[0].set_value("AI 분석 결과").run()
    assert at.session_state["cut_value"] == 12.0
