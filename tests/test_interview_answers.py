"""예상 답변 기능 테스트: 구체적 답변 생성, 기록에 없는 수치 검출, 역량 분석 요약 문구."""
import json

from conftest import ScriptedClient

import agents
from grounding import unsupported_numbers
from mock_llm import MockLLMClient
from pipeline import run_pipeline
from report import gap_headline, to_markdown


def test_unsupported_numbers_ignores_blanks_and_known_values():
    src = "응답 시간을 약 1.2초에서 0.3초로 단축, 4인 팀"
    assert unsupported_numbers("1.2초에서 0.3초로 줄였고 4인 팀이었습니다", src) == []
    assert unsupported_numbers("매출이 30% 늘었습니다 [팀 규모 5명]", src) == ["30"]


def test_llm_invented_number_is_flagged(sample):
    """LLM이 예상 답변에 기록에 없는 수치(50%)를 넣으면 코드가 잡아낸다."""
    res = run_pipeline("부족한 역량 분석", sample, MockLLMClient(), model_name="mock")
    iv = {"questions": [{
        "question": "Q", "qtype": "프로젝트·경험", "related_experience_ids": [1],
        "answer_steps": [{"step": "결과", "content": "응답 시간 1.2초 → 0.3초"}],
        "sample_answer": "응답 시간을 1.2초에서 0.3초로 줄였고 사용자 만족도가 50% 올랐습니다.",
        "follow_ups": ["왜?"], "cautions": []}]}
    client = ScriptedClient({"interview": [json.dumps(iv, ensure_ascii=False)]})
    out = agents.run_interview_agent(client, res.results["posting"], res.results["matching"],
                                     res.results["gap"], sample.experiences, 1)
    q = out.questions[0]
    assert q.unverified_numbers == ["50"]
    assert "50" in q.cautions[0] and out.warnings
    # 프롬프트에 예상 답변 작성 규칙이 들어갔는지
    assert "sample_answer" in client.calls[0]["system"] and "대괄호" in client.calls[0]["system"]


def test_demo_answers_are_concrete_and_grounded(sample):
    res = run_pipeline("맞춤형 면접 질문 생성", sample, MockLLMClient(), model_name="mock")
    qs = res.results["interview"].questions
    assert all(q.sample_answer and len(q.answer_steps) >= 4 and q.follow_ups for q in qs)
    proj = next(q for q in qs if q.qtype == "프로젝트·경험")
    assert "0.3초" in proj.sample_answer and "FastAPI" in proj.sample_answer   # 경험 기록 내용 사용
    collab = next(q for q in qs if q.qtype == "협업·의사소통")
    assert "[" in collab.sample_answer                                         # 기록에 없는 부분은 빈칸
    assert all(not q.unverified_numbers for q in qs)                            # 수치 지어내지 않음
    md = to_markdown(res.results, sample.experiences)
    assert "**예상 답변**" in md and "예상 꼬리 질문" in md


def test_gap_headline(sample):
    res = run_pipeline("부족한 역량 분석", sample, MockLLMClient(), model_name="mock")
    big, sub = gap_headline(res.results["gap"], res.results["posting"].req_map())
    assert big.startswith("필수 역량 3개 중") and "근거" in sub or "구체화" in sub
