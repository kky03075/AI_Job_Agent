"""전체 파이프라인 테스트: 단계 순서, 목적별 실행, 캐시 재사용, 입력 검증."""
from mock_llm import MockLLMClient
from pipeline import run_pipeline
from schemas import Experience, PostingInput


def _run(ctx, purpose, cache, log=None, force=False):
    client = MockLLMClient()
    calls = []
    orig = client.complete

    def spy(system, user, *, task, context):
        calls.append(task)
        return orig(system, user, task=task, context=context)
    client.complete = spy
    res = run_pipeline(purpose, ctx, client, model_name="mock", cache_get=cache.get,
                       cache_put=lambda k, s, r: cache.__setitem__(k, r),
                       on_progress=(lambda *a: log.append(a)) if log is not None else None, force=force)
    return res, calls


def test_full_pipeline_runs_four_agents_in_order(sample):
    log = []
    res, calls = _run(sample, "전체 취업 준비 분석", {}, log)
    assert not res.errors
    assert calls == ["posting", "matching", "gap", "interview"]
    assert set(res.results) == {"posting", "matching", "gap", "interview"}
    assert [x[0] for x in log if x[1] == "running"] == ["posting", "matching", "gap", "interview"]
    assert log[-1] == ("all", "done", "분석 완료")
    assert len(res.results["interview"].questions) == 9


def test_purpose_runs_only_needed_stages(sample):
    res, calls = _run(sample, "채용공고 핵심 역량 분석", {})
    assert calls == ["posting"]
    res, calls = _run(sample, "직무 관련 경험 추천", {})
    assert calls == ["posting", "matching"]


def test_cache_reuse_and_partial_invalidation(sample):
    cache = {}
    _run(sample, "전체 취업 준비 분석", cache)
    res, calls = _run(sample, "전체 취업 준비 분석", cache)
    assert calls == [] and all(res.from_cache.values())              # 입력 동일 → AI 호출 0회

    sample.n_questions = 5                                             # 질문 수만 변경
    res, calls = _run(sample, "전체 취업 준비 분석", cache)
    assert calls == ["interview"]

    sample.experiences.append(Experience(id=10, title="추가 경험", description="Docker로 배포 실습"))
    res, calls = _run(sample, "전체 취업 준비 분석", cache)            # 경험 변경 → 공고 분석은 재사용
    assert calls == ["matching", "gap", "interview"]

    res, calls = _run(sample, "전체 취업 준비 분석", cache, force=True)  # 강제 재분석
    assert calls == ["posting", "matching", "gap", "interview"]


def test_reuse_experiences_for_new_posting(sample):
    """같은 경험 라이브러리로 다른 직무 공고를 분석 (경험 재사용)."""
    cache = {}
    _run(sample, "전체 취업 준비 분석", cache)
    sample.posting = PostingInput(company="가온전자", job_title="데이터 분석", body=(
        "담당 업무\n- 생산 데이터 분석 및 시각화\n\n자격 요건\n- Python과 Pandas를 활용한 데이터 분석 경험\n"
        "- 데이터 시각화 도구 활용 능력\n\n우대 사항\n- 정보처리기사 자격증"))
    res, calls = _run(sample, "부족한 역량 분석", cache)
    assert calls == ["posting", "matching", "gap"]
    top = res.results["matching"].top3
    assert top and top[0] == 2                                          # 데이터 분석 공모전 경험이 1위


def test_missing_posting_blocks_analysis(sample):
    sample.posting = PostingInput()
    res, calls = _run(sample, "전체 취업 준비 분석", {})
    assert calls == [] and any("채용공고" in e for e in res.errors)


def test_missing_experiences_blocks_matching(sample):
    sample.experiences = []
    res, _ = _run(sample, "직무 관련 경험 추천", {})
    assert any("경험" in e for e in res.errors)
    res, calls = _run(sample, "채용공고 핵심 역량 분석", {})            # 공고 분석은 경험 없이도 가능
    assert calls == ["posting"] and not res.errors


def test_agent_failure_stops_pipeline(sample):
    class Broken(MockLLMClient):
        def complete(self, system, user, *, task, context):
            if task == "gap":
                return "not json"
            return super().complete(system, user, task=task, context=context)
    res = run_pipeline("전체 취업 준비 분석", sample, Broken(), model_name="mock")
    assert "gap" not in res.results and "interview" not in res.results
    assert any("역량 비교" in e for e in res.errors)
