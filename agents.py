"""4개의 AI Agent.

각 Agent는 같은 패턴을 따릅니다.
  ① 입력 데이터 준비(이전 Agent의 JSON 결과 포함)
  ② 전용 시스템 프롬프트 + 데이터 블록으로 LLM 호출
  ③ Pydantic 구조 검증 (llm_client.call_structured)
  ④ 근거 검증·후처리 (grounding.py)
  ⑤ 다음 Agent가 사용할 구조화된 결과 반환
"""
from __future__ import annotations

import prompts
from grounding import verify_gap, verify_interview, verify_matching, verify_posting, verify_research
from llm_client import LLMClient, call_structured
from schemas import (NewsItem, ResearchBrief, Experience, GapAnalysis, InterviewSet, MatchingResult, PostingAnalysis,
                     PostingInput, Profile, Skills)


def _profile_for_llm(profile: Profile) -> dict:
    """외부 API로 보내는 취업 목표 정보(이름·연락처 등 개인정보는 애초에 수집하지 않음)."""
    return {"희망 직무": profile.desired_job, "희망 산업": profile.industry,
            "지원 유형": profile.apply_type, "전공 및 학력": profile.education}


def _experiences_for_llm(experiences: list[Experience]) -> list[dict]:
    keys = {"title": "경험명", "exp_type": "유형", "period": "기간", "description": "활동 설명",
            "role": "담당 역할", "skills": "사용 기술·역량", "problem_solving": "문제 해결 과정",
            "results": "결과 및 성과", "highlights": "강조할 내용"}
    out = []
    for e in experiences:
        d = {"id": e.id}
        d.update({label: getattr(e, k) for k, label in keys.items() if getattr(e, k)})
        out.append(d)
    return out


def _skills_for_llm(skills: Skills) -> dict:
    labels = {"tools": "보유 기술·도구", "languages": "프로그래밍 언어", "certificates": "자격증",
              "education_courses": "교육 이수", "foreign_languages": "외국어", "others": "기타 역량"}
    # preferential(우대 대상)은 민감 정보일 수 있어 외부 AI로 보내지 않는다
    return {labels[k]: v for k, v in skills.model_dump().items() if k in labels and v.strip()}


def _requirements_for_llm(posting: PostingAnalysis) -> list[dict]:
    return [{"id": r.id, "역량": r.name, "구분": r.category, "출처": r.source,
             "중요도": r.importance, "공고 근거": r.evidence_quote} for r in posting.requirements]


# ---------------------------------------------------------------------------
# Agent 1. 채용공고 분석
# ---------------------------------------------------------------------------
def run_posting_agent(client: LLMClient, posting_in: PostingInput, profile: Profile) -> PostingAnalysis:
    text = posting_in.combined_text()
    user = prompts.build_user_message(
        "다음 채용공고를 분석하라.",
        [("사용자가 입력한 기업명/직무", {"기업명": posting_in.company or profile.target_company,
                                     "직무": posting_in.job_title or profile.desired_job}),
         ("채용공고", text)])
    result = call_structured(client, prompts.POSTING_SYSTEM, user, PostingAnalysis, task="posting",
                             context={"posting_input": posting_in, "profile": profile})
    return verify_posting(result, text, posting_in.company or profile.target_company,
                          posting_in.job_title or profile.desired_job)


# ---------------------------------------------------------------------------
# Agent 2. 경험 매칭
# ---------------------------------------------------------------------------
def run_matching_agent(client: LLMClient, posting: PostingAnalysis, experiences: list[Experience],
                       skills: Skills, profile: Profile) -> MatchingResult:
    user = prompts.build_user_message(
        "요구 역량과 각 경험의 관련성을 평가하라.",
        [("직무 요구 역량 (Agent 1 결과)", {"기업": posting.company, "직무": posting.job_title,
                                         "주요 업무": posting.main_tasks,
                                         "인재상·공통 역량": posting.core_values,
                                         "요구 역량": _requirements_for_llm(posting)}),
         ("취업 목표", _profile_for_llm(profile)),
         ("등록된 경험", _experiences_for_llm(experiences)),
         ("직접 입력한 보유 역량(참고용)", _skills_for_llm(skills) or "없음")])
    result = call_structured(client, prompts.MATCHING_SYSTEM, user, MatchingResult, task="matching",
                             context={"posting": posting, "experiences": experiences, "skills": skills})
    return verify_matching(result, posting, experiences)


# ---------------------------------------------------------------------------
# Agent 3. 역량 분석
# ---------------------------------------------------------------------------
def run_gap_agent(client: LLMClient, posting: PostingAnalysis, matching: MatchingResult,
                  experiences: list[Experience], skills: Skills) -> GapAnalysis:
    match_summary = [
        {"experience_id": em.experience_id, "관련성 점수": em.score,
         "근거": [{"requirement_id": m.requirement_id, "level": m.level, "evidence": m.evidence,
                  "근거 확인": m.verified} for m in em.matches]}
        for em in matching.experiences]
    user = prompts.build_user_message(
        "모든 요구 역량에 대해 보유 근거를 판정하라.",
        [("직무 요구 역량 (Agent 1 결과)", _requirements_for_llm(posting)),
         ("경험 매칭 결과 (Agent 2 결과)", match_summary),
         ("등록된 경험 원문", _experiences_for_llm(experiences)),
         ("직접 입력한 보유 역량", _skills_for_llm(skills) or "없음")])
    result = call_structured(client, prompts.GAP_SYSTEM, user, GapAnalysis, task="gap",
                             context={"posting": posting, "matching": matching,
                                      "experiences": experiences, "skills": skills})
    return verify_gap(result, posting, experiences)


# ---------------------------------------------------------------------------
# Agent 4. 면접 질문
# ---------------------------------------------------------------------------
def resolve_formats(posting: PostingAnalysis, chosen: list[str] | None) -> list[str]:
    """사용자가 고른 면접 방식 → 없으면 공고에서 확인된 방식 → 그것도 없으면 개별 면접."""
    from schemas import INTERVIEW_FORMATS
    picked = [f for f in (chosen or []) if f in INTERVIEW_FORMATS]
    return picked or [f.name for f in posting.interview_formats] or ["개별 면접"]


def run_interview_agent(client: LLMClient, posting: PostingAnalysis, matching: MatchingResult,
                        gap: GapAnalysis, experiences: list[Experience], n_questions: int,
                        formats: list[str] | None = None, issues: list[dict] | None = None) -> InterviewSet:
    formats = resolve_formats(posting, formats)
    n_questions = n_questions if "개별 면접" in formats else 0
    exp_by_id = {e.id: e for e in experiences}
    top = [exp_by_id[i] for i in matching.top3 if i in exp_by_id] or experiences[:3]
    gaps = [{"requirement_id": a.requirement_id, "역량": posting.req_map()[a.requirement_id].name,
             "판정": a.status} for a in gap.assessments if a.status != "확인됨"]
    user = prompts.build_user_message(
        f"준비할 면접 방식: {', '.join(formats)}. 개별 면접 질문은 정확히 {n_questions}개 만들어라.",
        [("준비할 면접 방식", {"방식": formats, "기업 유형": posting.org_type,
                         "공고의 면접 정보": [f.model_dump(exclude={"evidence_quote"}) for f in posting.interview_formats]}),
         ("채용공고 분석 (Agent 1 결과)", {"기업": posting.company, "직무": posting.job_title,
                                        "인재상": posting.core_values,
                                        "주요 업무": posting.main_tasks,
                                        "요구 역량": _requirements_for_llm(posting)}),
         ("추천 경험 TOP 3 (Agent 2 결과)", _experiences_for_llm(top)),
         ("경험별 강조 포인트 (Agent 2 결과)",
          [{"experience_id": em.experience_id, "강조": em.emphasis_points}
           for em in matching.experiences if em.experience_id in matching.top3]),
         ("추가 확인·보완 필요 역량 (Agent 3 결과)", gaps or "없음"),
         ("최신 이슈(참고)", issues or "없음"),
         ("직무 외 경험에서 살릴 역량 (Agent 2 결과)",
          [{"experience_id": em.experience_id, "경험 기록": _experiences_for_llm([exp_by_id[em.experience_id]])[0],
            "살릴 역량": [{"역량": t.competency, "연결": t.target, "근거": t.evidence} for t in em.transferable]}
           for em in matching.experiences if em.transferable and em.experience_id in exp_by_id] or "없음")])
    result = call_structured(client, prompts.INTERVIEW_SYSTEM, user, InterviewSet, task="interview",
                             context={"posting": posting, "matching": matching, "gap": gap,
                                      "experiences": experiences, "n_questions": n_questions,
                                      "formats": formats, "issues": issues or []})
    return verify_interview(result, posting, experiences, n_questions, formats)



# ---------------------------------------------------------------------------
# 기업 리서치 Agent (인재상 · 최신 뉴스 · 사회 이슈)
# ---------------------------------------------------------------------------
def run_research_agent(client: LLMClient, posting: PostingAnalysis, values: list[str], value_source: str,
                       experiences: list[Experience], news: list[NewsItem]) -> ResearchBrief:
    user = prompts.build_user_message(
        "인재상 가이드와 이슈 브리핑을 만들어라.",
        [("지원 기업", {"기업": posting.company, "직무": posting.job_title, "기업 유형": posting.org_type,
                    "주요 업무": posting.main_tasks}),
         ("인재상", values or "없음"),
         ("등록된 경험", _experiences_for_llm(experiences)),
         ("뉴스 헤드라인", [{"id": n.id, "종류": n.kind, "제목": n.title, "언론사": n.source, "날짜": n.published}
                       for n in news] or "없음")])
    result = call_structured(client, prompts.RESEARCH_SYSTEM, user, ResearchBrief, task="research",
                             context={"posting": posting, "values": values, "experiences": experiences, "news": news})
    result.value_source = value_source
    return verify_research(result, values, experiences, news)
