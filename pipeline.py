"""Agent 실행 순서 관리 (오케스트레이터).

STEP 2 채용공고 분석 → STEP 3 경험 매칭 → STEP 4 역량 비교 → STEP 5 면접 질문

- 분석 목적에 따라 필요한 단계만 실행 (config.ANALYSIS_PURPOSES)
- 각 단계의 '입력 해시'를 계산해, 입력이 같으면 저장된 결과를 재사용 (AI 호출 생략)
  · 단계 해시 = 해당 단계의 직접 입력 + 앞 단계의 해시
  · 예) 경험만 수정 → 채용공고 분석은 재사용, 매칭부터 다시 실행
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable

import agents
from config import ANALYSIS_PURPOSES, MIN_POSTING_CHARS, STAGE_LABELS
from llm_client import LLMClient
from schemas import (Experience, GapAnalysis, InterviewSet, MatchingResult, PostingAnalysis,
                     PostingInput, Profile, Skills)

STAGE_MODELS = {"posting": PostingAnalysis, "matching": MatchingResult,
                "gap": GapAnalysis, "interview": InterviewSet}
PROMPT_VERSION = "v3"  # 프롬프트를 바꾸면 올려서 이전 캐시를 무효화

ProgressFn = Callable[[str, str, str], None]  # (stage, status, message)


@dataclass
class AnalysisContext:
    profile: Profile
    posting: PostingInput
    experiences: list[Experience]
    skills: Skills
    n_questions: int = 9
    interview_formats: list[str] = field(default_factory=list)   # 비우면 공고에서 확인된 방식 사용
    issues: list[dict] = field(default_factory=list)              # 기업 리서치의 최신 이슈 요약 (선택)


@dataclass
class PipelineResult:
    results: dict[str, object] = field(default_factory=dict)   # stage -> Pydantic 결과
    from_cache: dict[str, bool] = field(default_factory=dict)
    hashes: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _h(*parts) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def stage_hashes(ctx: AnalysisContext, model_name: str) -> dict[str, str]:
    exps = [e.model_dump() for e in ctx.experiences]
    h1 = _h(PROMPT_VERSION, model_name, "posting", ctx.posting.model_dump(),
            ctx.profile.target_company, ctx.profile.desired_job)
    h2 = _h(h1, "matching", exps, ctx.skills.model_dump(), ctx.profile.model_dump())
    h3 = _h(h2, "gap")
    h4 = _h(h3, "interview", ctx.n_questions, sorted(ctx.interview_formats), ctx.issues)
    return {"posting": h1, "matching": h2, "gap": h3, "interview": h4}


def validate_inputs(ctx: AnalysisContext, purpose: str) -> list[str]:
    """실행 전 입력 확인. 문제가 있으면 안내 메시지 목록을 반환."""
    problems = []
    if purpose not in ANALYSIS_PURPOSES:
        problems.append("알 수 없는 분석 목적입니다.")
        return problems
    if len(ctx.posting.combined_text()) < MIN_POSTING_CHARS:
        problems.append("채용공고 내용이 없거나 너무 짧습니다. '채용공고 분석' 화면에서 공고를 입력해 주세요.")
    if not (ctx.profile.desired_job or ctx.posting.job_title):
        problems.append("희망 직무 또는 채용 직무를 입력해 주세요.")
    stages = ANALYSIS_PURPOSES[purpose]
    if "matching" in stages and not ctx.experiences:
        problems.append("등록된 경험이 없습니다. '나의 경험 라이브러리'에서 경험을 1개 이상 등록해 주세요.")
    if not 3 <= ctx.n_questions <= 20:
        problems.append("면접 질문 수는 3~20개 사이로 설정해 주세요.")
    return problems


def run_pipeline(purpose: str, ctx: AnalysisContext, client: LLMClient, *, model_name: str,
                 cache_get: Callable[[str], dict | None] | None = None,
                 cache_put: Callable[[str, str, dict], None] | None = None,
                 on_progress: ProgressFn | None = None, force: bool = False) -> PipelineResult:
    progress = on_progress or (lambda *a: None)
    out = PipelineResult()
    problems = validate_inputs(ctx, purpose)
    if problems:
        out.errors = problems
        return out

    hashes = stage_hashes(ctx, model_name)
    out.hashes = hashes
    stages = ANALYSIS_PURPOSES[purpose]
    r = out.results

    runners = {
        "posting": lambda: agents.run_posting_agent(client, ctx.posting, ctx.profile),
        "matching": lambda: agents.run_matching_agent(client, r["posting"], ctx.experiences, ctx.skills, ctx.profile),
        "gap": lambda: agents.run_gap_agent(client, r["posting"], r["matching"], ctx.experiences, ctx.skills),
        "interview": lambda: agents.run_interview_agent(client, r["posting"], r["matching"], r["gap"],
                                                        ctx.experiences, ctx.n_questions, ctx.interview_formats,
                                                        ctx.issues),
    }

    for stage in stages:
        label = STAGE_LABELS[stage]
        key = hashes[stage]
        cached = None if force or cache_get is None else cache_get(key)
        if cached is not None:
            r[stage] = STAGE_MODELS[stage].model_validate(cached)
            out.from_cache[stage] = True
            progress(stage, "cached", f"{label}: 이전 결과 재사용 (입력 변경 없음)")
            continue
        progress(stage, "running", f"{label} 중...")
        try:
            r[stage] = runners[stage]()
        except Exception as e:  # LLMError 포함 — 이후 단계는 실행하지 않음
            out.errors.append(f"{label} 단계에서 오류가 발생했습니다: {e}")
            progress(stage, "error", f"{label} 실패")
            return out
        out.from_cache[stage] = False
        if cache_put:
            cache_put(key, stage, r[stage].model_dump())
        progress(stage, "done", f"{label} 완료")
    progress("all", "done", "분석 완료")
    return out
