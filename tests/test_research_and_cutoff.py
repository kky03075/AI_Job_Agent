"""합격선 분석, 뉴스 불러오기(RSS 파싱), 기업 리서치 Agent 테스트."""
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest
from conftest import ROOT, ScriptedClient

import agents
import news
from mock_llm import MockLLMClient
from pipeline import AnalysisContext, run_pipeline
from schemas import Experience, PostingInput, Profile, Skills
from screening import auto_held, target_analysis


@pytest.fixture
def public():
    d = json.loads((ROOT / "sample_data" / "public_experiences.json").read_text(encoding="utf-8"))
    return AnalysisContext(
        profile=Profile(**d["profile"]),
        posting=PostingInput(company="한빛전력공사", job_title="전기 분야 신입",
                             body=(ROOT / "sample_data" / "public_posting.txt").read_text(encoding="utf-8")),
        experiences=[Experience(id=i, **e) for i, e in enumerate(d["experiences"], 1)],
        skills=Skills(**d["skills"]), n_questions=5)


@pytest.fixture
def posting(public):
    return run_pipeline("채용공고 핵심 역량 분석", public, MockLLMClient(), model_name="m").results["posting"]


# --- 합격선 -------------------------------------------------------------------
def test_target_status_and_paths(public, posting):
    held = {k for k, v in auto_held(posting.screening, public.skills).items() if v}     # 현재 9점
    t = target_analysis(posting.screening, held, cutoff=8, margin=2)
    assert t.status == "합격선 근접" and t.need_target == 1
    t = target_analysis(posting.screening, held, cutoff=12, margin=2)
    assert t.status == "합격선 미달" and (t.need_cutoff, t.need_target) == (3, 5)
    assert [r.item for r in t.paths[0][0]] == ["전기기사", "TOEIC 900점 이상"] and t.paths[0][1] == 17
    assert all(r.category != "우대" for rs, _ in t.paths for r in rs)   # 지역인재는 취득 경로에서 제외
    t = target_analysis(posting.screening, held, cutoff=6, margin=2)
    assert t.status == "안정권" and not t.paths
    t = target_analysis(posting.screening, held, cutoff=17, margin=2)    # 우대 제외 최대 18점 < 19점
    assert not t.reachable and t.paths and t.paths[0][1] >= 17


def test_cutoff_only_when_stated_in_posting(public):
    resp = MockLLMClient()._posting({"posting_input": public.posting, "profile": public.profile})
    resp["screening"]["cutoff"] = 12
    resp["screening"]["cutoff_quote"] = "서류 합격선은 가산점 12점입니다"            # 공고에 없는 합격선
    client = ScriptedClient({"posting": [json.dumps(resp, ensure_ascii=False)]})
    p = agents.run_posting_agent(client, public.posting, public.profile)
    assert p.screening.cutoff is None and any("합격 기준" in w for w in p.warnings)


# --- 뉴스 RSS -----------------------------------------------------------------
def _rss(entries):
    items = "".join(
        f"<item><title>{t} - {src}</title><link>https://example.com/{i}</link>"
        f"<pubDate>{format_datetime(datetime.now(timezone.utc) - timedelta(days=d))}</pubDate>"
        f"<source url='https://example.com'>{src}</source></item>"
        for i, (t, src, d) in enumerate(entries))
    return f"<?xml version='1.0'?><rss><channel>{items}</channel></rss>"


def test_parse_rss_cleans_dedupes_and_filters():
    xml = _rss([("에너지공사, 설비 투자 확대", "가나일보", 1), ("에너지공사, 설비 투자 확대", "다라신문", 2),
                ("전력망 보강 논의", "가나일보", 3), ("아주 오래된 기사", "가나일보", 400)])
    items = news.parse_rss(xml, "기업", "에너지공사")
    assert [i.title for i in items] == ["에너지공사, 설비 투자 확대", "전력망 보강 논의"]
    assert items[0].source == "가나일보" and items[0].link.startswith("https://") and items[0].published


def test_fetch_all_reports_errors_without_crashing(monkeypatch):
    def fake_get(url, timeout=10):
        if "NATION" in url:
            raise news.NewsError("연결 실패")
        return _rss([("업계 소식", "가나일보", 1)]) if "%EC%A0%84%EB%A0%A5" in url else _rss([])
    monkeypatch.setattr(news, "_get", fake_get)
    items, errors = news.fetch_all("없는회사", "전력")
    assert [i.kind for i in items] == ["업계"]
    assert any("뉴스가 없습니다" in e for e in errors) and any("사회" in e for e in errors)


# --- 기업 리서치 Agent ----------------------------------------------------------
def test_research_demo(public, posting):
    r = agents.run_research_agent(MockLLMClient(), posting, posting.core_values, "채용공고",
                                  public.experiences, news.load_sample())
    assert [g.value for g in r.value_guides] == posting.core_values
    assert len({g.experience_ids[0] for g in r.value_guides}) == 3       # 인재상마다 다른 경험
    assert {i.kind for i in r.issues} == {"기업", "업계", "사회"}


def test_research_grounding(public, posting):
    sample = news.load_sample()
    resp = {"value_guides": [
        {"value": posting.core_values[0], "experience_ids": [1, 99], "evidence": "안전 수칙 점검표를 만들어 매 시험 전 팀원과 함께 확인했습니다"},
        {"value": posting.core_values[1], "experience_ids": [3], "evidence": "해외 봉사단을 이끌며 50명을 관리했습니다"}],   # 환각
        "issues": [{"kind": "기업", "title": "설비 교체", "news_ids": [sample[0].id]},
                   {"kind": "사회", "title": "근거 없는 이슈", "news_ids": ["x000000"]}]}
    client = ScriptedClient({"research": [json.dumps(resp, ensure_ascii=False)]})
    r = agents.run_research_agent(client, posting, posting.core_values, "채용공고", public.experiences, sample)
    g0, g1, g2 = r.value_guides
    assert g0.experience_ids == [1] and g0.verified
    assert g1.verified is False and g1.evidence == "" and g1.experience_ids == []
    assert g2.value == posting.core_values[2]                            # 누락된 인재상도 자리 유지
    assert [i.title for i in r.issues] == ["설비 교체"]
    assert "뉴스 헤드라인" in client.calls[0]["user"] and "지어내지 않는다" in client.calls[0]["system"]


def test_issues_flow_into_interview(public):
    cache = {}
    put = lambda k, s, r: cache.__setitem__(k, r)
    public.interview_formats = ["PT 면접"]
    run_pipeline("맞춤형 면접 질문 생성", public, MockLLMClient(), model_name="m", cache_get=cache.get, cache_put=put)
    public.issues = [{"title": "전력 설비 점검에 드론·AI 도입 확산", "kind": "업계", "summary": "s", "why": "w"}]
    res = run_pipeline("맞춤형 면접 질문 생성", public, MockLLMClient(), model_name="m", cache_get=cache.get, cache_put=put)
    assert res.from_cache["interview"] is False and res.from_cache["gap"] is True
    pt = res.results["interview"].pt_topics
    assert pt[0].basis == "최신 이슈 기반" and "드론" in pt[0].title
