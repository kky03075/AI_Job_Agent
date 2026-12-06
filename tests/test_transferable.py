"""직무와 다른 경험에서 '살릴 수 있는 역량'을 찾는 기능 테스트."""
import json

from conftest import ScriptedClient

import agents
from mock_llm import MockLLMClient
from pipeline import run_pipeline
from report import to_markdown


def test_core_values_and_transferable_in_demo(sample):
    res = run_pipeline("맞춤형 면접 질문 생성", sample, MockLLMClient(), model_name="mock")
    p, m = res.results["posting"], res.results["matching"]
    assert "고객 관점에서 문제를 바라보는 사람" in p.core_values          # 인재상 추출
    cafe = next(e for e in m.experiences if e.experience_id == 4)        # 카페 아르바이트
    assert cafe.score == 0 and cafe.relevance_type == "간접 활용 가능"
    comps = [t.competency for t in cafe.transferable]
    assert "고객 요구 파악·응대" in comps
    assert all(t.target and t.evidence and t.how_to_use for t in cafe.transferable)
    md = to_markdown(res.results, sample.experiences)
    assert "직무 외 경험에서 살릴 역량" in md and "카페 아르바이트" in md


def test_unsupported_transferable_is_dropped(sample):
    """LLM이 경험에 없는 근거로 역량을 연결하면 제외하고, 남은 것이 없으면 '연결 근거 부족'."""
    posting = run_pipeline("채용공고 핵심 역량 분석", sample, MockLLMClient(), model_name="mock").results["posting"]
    resp = {"experiences": [
        {"experience_id": 4, "matches": [], "transferable": [
            {"competency": "고객 요구 파악", "target": "인재상: 고객 관점", "requirement_id": "R99",
             "evidence": "주말 카페에서 주문 응대와 매장 운영을 담당했습니다", "how_to_use": "..."},
            {"competency": "데이터 분석", "target": "R6", "requirement_id": "R6",
             "evidence": "매출 데이터를 엑셀로 분석해 재고를 줄였습니다", "how_to_use": "..."}]},   # 환각
        {"experience_id": 2, "matches": [], "transferable": [
            {"competency": "x", "target": "y", "evidence": "존재하지 않는 문장입니다 완전히"}]}]}
    client = ScriptedClient({"matching": [json.dumps(resp, ensure_ascii=False)]})
    m = agents.run_matching_agent(client, posting, sample.experiences, sample.skills, sample.profile)
    cafe = next(e for e in m.experiences if e.experience_id == 4)
    assert [t.competency for t in cafe.transferable] == ["고객 요구 파악"]
    assert cafe.transferable[0].requirement_id == ""                        # 없는 id 제거
    assert cafe.relevance_type == "간접 활용 가능"
    assert next(e for e in m.experiences if e.experience_id == 2).relevance_type == "연결 근거 부족"
    assert any("2건" in w for w in m.warnings)
    assert "인재상·공통 역량" in client.calls[0]["user"] and "transferable" in client.calls[0]["system"]
