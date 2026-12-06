"""LLM 응답 처리 테스트: JSON 추출, 스키마 검증 실패 시 재요청, 최종 실패 처리."""
import pytest
from conftest import ScriptedClient

from llm_client import LLMError, call_structured, extract_json
from schemas import InterviewSet


def test_extract_json_handles_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('결과입니다: {"a": [1, 2]} 끝') == {"a": [1, 2]}


def test_repair_after_invalid_json_and_schema():
    good = '{"questions": [{"question": "Q", "qtype": "문제 해결"}], "general_tips": []}'
    client = ScriptedClient({"interview": [
        "이건 JSON이 아닙니다",                                    # JSON 오류
        '{"questions": [{"question": "Q", "qtype": "잘못된유형"}]}',  # 스키마 오류
        good]})
    result = call_structured(client, "sys", "user", InterviewSet, task="interview")
    assert result.questions[0].qtype == "문제 해결"
    assert len(client.calls) == 3
    assert "이전 응답의 문제" in client.calls[1]["user"]   # 오류 내용을 알려 주고 재요청
    assert "qtype" in client.calls[2]["user"]


def test_gives_up_with_friendly_error():
    client = ScriptedClient({"interview": ["x", "y", "z"]})
    with pytest.raises(LLMError):
        call_structured(client, "sys", "user", InterviewSet, task="interview", max_repairs=2)


def test_openai_client_requires_key():
    from llm_client import OpenAIClient
    with pytest.raises(LLMError):
        OpenAIClient(api_key="", model="m")
