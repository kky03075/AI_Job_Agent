"""공기업 기능 테스트: 서류 가산점 계산, 면접 방식 추출·맞춤 준비, 우대 정보 비전송."""
import json
from pathlib import Path

import pytest
from conftest import ROOT, ScriptedClient

import agents
from mock_llm import MockLLMClient
from pipeline import AnalysisContext, run_pipeline
from schemas import (CategoryCap, Experience, PostingInput, Profile, ScoreRule, ScreeningCriteria, Skills)
from screening import auto_held, compute, parse_language


@pytest.fixture
def public():
    d = json.loads((ROOT / "sample_data" / "public_experiences.json").read_text(encoding="utf-8"))
    return AnalysisContext(
        profile=Profile(**d["profile"]),
        posting=PostingInput(company="한빛전력공사", job_title="전기 분야 신입",
                             body=(ROOT / "sample_data" / "public_posting.txt").read_text(encoding="utf-8")),
        experiences=[Experience(id=i, **e) for i, e in enumerate(d["experiences"], 1)],
        skills=Skills(**d["skills"]), n_questions=6)


# --- 가산점 계산 (코드) -------------------------------------------------------
def _criteria():
    R = ScoreRule
    return ScreeningCriteria(found=True, caps=[CategoryCap(category="자격증", cap=10), CategoryCap(category="어학", cap=5)],
                             rules=[R(id="S1", category="자격증", item="전기기사", points=10, group="전기"),
                                    R(id="S2", category="자격증", item="전기산업기사", points=6, group="전기"),
                                    R(id="S3", category="자격증", item="정보처리기사", points=6),
                                    R(id="S4", category="어학", item="TOEIC 800", points=3, group="어학", test="TOEIC", min_score=800),
                                    R(id="S5", category="어학", item="OPIc IH", points=5, group="어학", test="OPIc", min_level="IH"),
                                    R(id="S6", category="우대", item="지역인재", points=3)])


def test_language_parsing():
    assert parse_language("TOEIC 820 / 토익스피킹 150 / 오픽 IM") == {"TOEIC Speaking": 150.0, "TOEIC": 820.0, "OPIc": "IM1"}


def test_group_cap_and_marginal_gain():
    c = _criteria()
    sk = Skills(certificates="전기산업기사, 정보처리기사", foreign_languages="TOEIC 850")
    held = auto_held(c, sk)
    assert held["S2"] and held["S3"] and held["S4"] and held["S5"] is False and held["S6"] is None
    rep = compute(c, {k for k, v in held.items() if v})
    assert rep.total == 13          # 자격증 6+6=12 → 상한 10, 어학 3
    assert rep.max_total == 18      # 자격증 10 + 어학 5 + 우대 3
    gains = {r.id: g for r, g in rep.improvements}
    assert "S1" not in gains        # 전기기사를 따도 자격증은 이미 상한(10) → 이득 0
    assert gains["S5"] == 2 and gains["S6"] == 3


def test_unverified_rule_excluded_from_score(public):
    """AI가 공고에 없는 가산점 항목(또는 다른 점수)을 만들면 계산에서 빠진다."""
    resp = json.loads(json.dumps(MockLLMClient()._posting({"posting_input": public.posting, "profile": public.profile})))
    resp["screening"]["rules"].append({"category": "자격증", "item": "소방설비기사", "points": 5,
                                       "evidence_quote": "- 소방설비기사: 5점"})          # 공고에 없음
    resp["screening"]["rules"][0]["points"] = 12                                        # 전기기사 10점 → 12점으로 왜곡
    client = ScriptedClient({"posting": [json.dumps(resp, ensure_ascii=False)]})
    p = agents.run_posting_agent(client, public.posting, public.profile)
    bad = {r.item for r in p.screening.rules if not r.verified}
    assert bad == {"소방설비기사", "전기기사"}
    assert len([w for w in p.warnings if "가산점" in w]) == 2


# --- 공고 분석 ---------------------------------------------------------------
def test_public_posting_analysis(public):
    res = run_pipeline("채용공고 핵심 역량 분석", public, MockLLMClient(), model_name="mock")
    p = res.results["posting"]
    assert p.org_type == "공기업·공공기관"
    assert [(f.name, f.detail) for f in p.interview_formats] == [
        ("PT 면접", "1차 면접"), ("토론 면접", "1차 면접"), ("개별 면접", "2차 면접")]
    rep = compute(p.screening, {k for k, v in auto_held(p.screening, public.skills).items() if v})
    assert (rep.total, rep.max_total) == (9, 21)
    assert rep.improvements[0][0].item == "전기기사" and rep.improvements[0][1] == 4


def test_format_without_evidence_is_dropped(public):
    resp = MockLLMClient()._posting({"posting_input": public.posting, "profile": public.profile})
    resp["interview_formats"].append({"name": "상황 면접", "source": "명시", "evidence_quote": "3차 상황면접 실시"})
    client = ScriptedClient({"posting": [json.dumps(resp, ensure_ascii=False)]})
    p = agents.run_posting_agent(client, public.posting, public.profile)
    assert "상황 면접" not in [f.name for f in p.interview_formats]


# --- 면접 방식별 준비 ----------------------------------------------------------
def test_interview_follows_detected_formats(public):
    res = run_pipeline("맞춤형 면접 질문 생성", public, MockLLMClient(), model_name="mock")
    iv = res.results["interview"]
    assert iv.formats_used == ["PT 면접", "토론 면접", "개별 면접"]
    assert iv.pt_topics and iv.discussion_topics and not iv.situation_cases and len(iv.questions) == 6
    assert any("규정" in q.question for q in iv.questions)              # 공공기관 직업윤리 질문
    assert {t.format for t in iv.format_tips} == set(iv.formats_used)


def test_user_selected_formats_override(public):
    public.interview_formats = ["상황 면접"]
    res = run_pipeline("맞춤형 면접 질문 생성", public, MockLLMClient(), model_name="mock")
    iv = res.results["interview"]
    assert iv.formats_used == ["상황 면접"]
    assert iv.situation_cases and not iv.questions and not iv.pt_topics   # 개별 면접 미선택 → 질문 없음
    assert "민원" in iv.situation_cases[0].situation                     # 공기업 맞춤 상황


def test_format_change_reruns_only_interview(public):
    cache = {}
    put = lambda k, s, r: cache.__setitem__(k, r)
    run_pipeline("맞춤형 면접 질문 생성", public, MockLLMClient(), model_name="m", cache_get=cache.get, cache_put=put)
    public.interview_formats = ["토론 면접"]
    res = run_pipeline("맞춤형 면접 질문 생성", public, MockLLMClient(), model_name="m", cache_get=cache.get, cache_put=put)
    assert res.from_cache == {"posting": True, "matching": True, "gap": True, "interview": False}


def test_prompts_carry_formats_and_hide_preferential(public):
    public.skills.preferential = "지역인재"
    res = run_pipeline("부족한 역량 분석", public, MockLLMClient(), model_name="mock")
    sent = []

    class Spy(MockLLMClient):
        def complete(self, system, user, *, task, context):
            sent.append(user)
            return super().complete(system, user, task=task, context=context)
    agents.run_matching_agent(Spy(), res.results["posting"], public.experiences, public.skills, public.profile)
    agents.run_interview_agent(Spy(), res.results["posting"], res.results["matching"], res.results["gap"],
                               public.experiences, 5, ["PT 면접"])
    assert all("지역인재" not in u for u in sent)                         # 우대 정보는 외부로 보내지 않음
    assert "PT 면접" in sent[-1] and "공기업·공공기관" in sent[-1]
