"""실제 LLM API 연동 테스트 (선택).

API 비용이 발생하므로 기본적으로 건너뜁니다. 실행하려면:
    set RUN_LIVE_TESTS=1        (Windows PowerShell: $env:RUN_LIVE_TESTS="1")
    pytest tests/test_live_api.py -s
"""
import os

import pytest

from config import load_settings
from llm_client import build_client
from pipeline import run_pipeline

settings = load_settings()
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1" or not settings.has_api_key,
    reason="RUN_LIVE_TESTS=1 과 OPENAI_API_KEY가 필요합니다.")


def test_live_full_pipeline(sample):
    sample.n_questions = 5
    res = run_pipeline("전체 취업 준비 분석", sample, build_client(settings), model_name=settings.model,
                       on_progress=lambda s, st, msg: print(msg))
    assert not res.errors, res.errors
    p = res.results["posting"]
    assert p.requirements and all(r.id for r in p.requirements)
    assert res.results["matching"].top3
    assert len(res.results["gap"].assessments) == len(p.requirements)
    assert len(res.results["interview"].questions) == 5
    print("\n경고:", p.warnings + res.results["matching"].warnings)
