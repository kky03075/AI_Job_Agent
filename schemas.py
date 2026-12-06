"""데이터 구조 정의 (Pydantic).

1) 사용자 입력 데이터: Profile, Skills, Experience, PostingInput
2) Agent 출력 데이터: PostingAnalysis, MatchingResult, GapAnalysis, InterviewSet

Agent 출력 모델의 필드 중 '코드가 채우는 값'(id, score, verified, warnings 등)은
기본값을 두어 LLM이 보내지 않아도 검증을 통과하고, 이후 grounding.py가 계산해 넣습니다.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# 사용자 입력
# ---------------------------------------------------------------------------
class Profile(BaseModel):
    desired_job: str = ""
    industry: str = ""
    target_company: str = ""
    apply_type: str = "선택 안 함"
    education: str = ""
    goal: str = ""


class Skills(BaseModel):
    tools: str = ""
    languages: str = ""
    certificates: str = ""
    education_courses: str = ""
    foreign_languages: str = ""
    others: str = ""
    preferential: str = ""        # 우대 대상(지역인재 등). 외부 AI로 보내지 않고 가산점 계산에만 사용

    def is_empty(self) -> bool:
        return not any(v.strip() for v in self.model_dump().values())


class Experience(BaseModel):
    id: int | None = None
    title: str
    exp_type: str = "프로젝트"
    period: str = ""
    description: str = ""
    role: str = ""
    skills: str = ""
    problem_solving: str = ""
    results: str = ""
    highlights: str = ""

    @property
    def skill_tags(self) -> list[str]:
        return [s.strip() for s in self.skills.replace("\n", ",").split(",") if s.strip()]

    def full_text(self) -> str:
        """근거 검증에 사용하는 경험 전체 텍스트."""
        parts = [self.title, self.description, self.role, self.skills,
                 self.problem_solving, self.results, self.highlights]
        return "\n".join(p for p in parts if p)


class PostingInput(BaseModel):
    company: str = ""
    job_title: str = ""
    body: str = ""
    tasks: str = ""
    qualifications: str = ""
    preferences: str = ""

    def combined_text(self) -> str:
        sections = [
            ("채용공고 본문", self.body),
            ("담당 업무", self.tasks),
            ("지원 자격", self.qualifications),
            ("우대사항", self.preferences),
        ]
        return "\n\n".join(f"[{name}]\n{text.strip()}" for name, text in sections if text.strip())


# ---------------------------------------------------------------------------
# Agent 1. 채용공고 분석
# ---------------------------------------------------------------------------
class Requirement(BaseModel):
    id: str = ""                                   # 코드가 R1, R2 ... 부여
    name: str
    category: Literal["필수", "우대"]
    source: Literal["명시", "추론"]                # 공고에 적힌 것인지, AI 추론인지
    evidence_quote: str = ""                       # 공고 원문 인용
    importance: int = Field(default=3, ge=1, le=5)
    reason: str = ""
    verified: bool = True                          # 코드: 인용문이 공고에 실제로 있는지

    @field_validator("importance", mode="before")
    @classmethod
    def _clamp(cls, v):
        try:
            return max(1, min(5, int(v)))
        except (TypeError, ValueError):
            return 3


OrgType = Literal["공기업·공공기관", "사기업", "미상"]
InterviewFormatName = Literal["개별 면접", "PT 면접", "토론 면접", "상황 면접"]
INTERVIEW_FORMATS = ["개별 면접", "PT 면접", "토론 면접", "상황 면접"]


class InterviewFormatInfo(BaseModel):
    """공고의 전형 절차에서 확인한 면접 방식."""
    name: InterviewFormatName
    source: Literal["명시", "추론"] = "명시"
    detail: str = ""                               # 예: "1차 면접", "6인 1조"
    evidence_quote: str = ""


class ScoreRule(BaseModel):
    """서류 전형 가산점 항목 1개 (공고 원문 그대로)."""
    id: str = ""                                   # 코드가 S1, S2 ... 부여
    category: str                                  # 자격증 / 한국사 / 어학 / 우대 / 기타
    item: str                                      # 예: 전기기사, TOEIC 800점 이상
    points: float
    group: str = ""                                # 같은 group에서는 최고 점수 1개만 인정
    test: str = ""                                 # 어학: TOEIC / TOEIC Speaking / TEPS / TOEFL / OPIc
    min_score: float | None = None                 # 어학 점수 기준 (이상)
    min_level: str = ""                            # OPIc 등급 기준 (이상)
    aliases: list[str] = []                        # 같은 자격을 뜻하는 다른 표기
    evidence_quote: str = ""
    verified: bool = True                          # 코드: 원문·점수가 공고에 있는지


class CategoryCap(BaseModel):
    category: str
    cap: float
    evidence_quote: str = ""


class ScreeningCriteria(BaseModel):
    found: bool = False
    caps: list[CategoryCap] = []
    rules: list[ScoreRule] = []
    notes: list[str] = []                          # 예: "동일 분야 최상위 1개만 인정"
    cutoff: float | None = None                    # 공고에 명시된 서류 합격 기준 점수 (있을 때만)
    cutoff_quote: str = ""
    cutoff_note: str = ""                          # 예: "채용 인원의 10배수 선발" (점수가 아닌 기준)


class PostingAnalysis(BaseModel):
    company: str = ""
    job_title: str = ""
    summary: str = ""
    main_tasks: list[str] = []
    requirements: list[Requirement] = []
    tech_stack: list[str] = []
    keywords: list[str] = []
    core_values: list[str] = []                    # 공고에 적힌 인재상·조직문화·공통 역량
    org_type: OrgType = "미상"
    interview_formats: list[InterviewFormatInfo] = []
    screening: ScreeningCriteria = ScreeningCriteria()
    inferred_notes: list[str] = []                 # 공고에 없지만 직무 특성상 추론한 내용
    conflicts: list[str] = []                      # 사용자 입력과 공고 내용의 충돌
    warnings: list[str] = []                       # 코드 검증 경고

    def req_map(self) -> dict[str, Requirement]:
        return {r.id: r for r in self.requirements}


# ---------------------------------------------------------------------------
# Agent 2. 경험 매칭
# ---------------------------------------------------------------------------
MatchLevel = Literal["강함", "부분", "없음"]


class RequirementMatch(BaseModel):
    requirement_id: str
    level: MatchLevel
    evidence: str = ""                             # 경험 원문에서 가져온 근거
    verified: bool = True                          # 코드: 근거가 경험 텍스트에 있는지


class TransferableSkill(BaseModel):
    """직무와 직접 관련이 없어도 이 공고에서 살릴 수 있는 역량."""
    competency: str                                # 살릴 수 있는 역량 (예: 고객 요구 파악)
    target: str = ""                               # 공고의 어떤 요구·업무·인재상과 연결되는지
    requirement_id: str = ""                       # 연결되는 요구 역량 id (없으면 빈 값)
    evidence: str = ""                             # 경험 기록 원문 인용
    how_to_use: str = ""                           # 자기소개서·면접에서의 표현 예시
    verified: bool = True                          # 코드: 근거가 경험 기록에 있는지


RelevanceType = Literal["직무 직접 관련", "간접 활용 가능", "연결 근거 부족"]


class ExperienceMatch(BaseModel):
    experience_id: int
    matches: list[RequirementMatch] = []
    related_competencies: list[str] = []
    recommendation_reason: str = ""
    emphasis_points: list[str] = []
    transferable: list[TransferableSkill] = []
    score: float = 0.0                             # 코드가 계산(0~100)
    relevance_type: RelevanceType = "연결 근거 부족"  # 코드가 분류
    rank: int = 0


class MatchingResult(BaseModel):
    experiences: list[ExperienceMatch] = []
    overall_comment: str = ""
    top3: list[int] = []                           # 코드가 계산
    warnings: list[str] = []


# ---------------------------------------------------------------------------
# Agent 3. 역량 분석
# ---------------------------------------------------------------------------
Status = Literal["확인됨", "추가확인필요", "미확인"]


class CompetencyAssessment(BaseModel):
    requirement_id: str
    status: Status
    evidence_source: Literal["경험", "직접입력", "경험+직접입력", "없음"] = "없음"
    evidence: str = ""
    related_experience_ids: list[int] = []
    priority: int = Field(default=3, ge=1, le=5)   # 보완 우선순위(5가 가장 시급)
    action: str = ""

    @field_validator("priority", mode="before")
    @classmethod
    def _clamp(cls, v):
        try:
            return max(1, min(5, int(v)))
        except (TypeError, ValueError):
            return 3


class LearningDirection(BaseModel):
    competency: str
    direction: str
    resource_type: str = ""


class ProjectSuggestion(BaseModel):
    title: str
    description: str
    target_competencies: list[str] = []


class GapAnalysis(BaseModel):
    assessments: list[CompetencyAssessment] = []
    learning_directions: list[LearningDirection] = []
    project_suggestions: list[ProjectSuggestion] = []
    summary: str = ""
    warnings: list[str] = []


# ---------------------------------------------------------------------------
# Agent 4. 면접 질문
# ---------------------------------------------------------------------------
QuestionType = Literal["직무·기술", "프로젝트·경험", "문제 해결", "협업·의사소통", "추가 확인 역량"]


class AnswerStep(BaseModel):
    """답변 구성 단계 (예: 상황 / 과제 / 행동 / 결과 / 직무 연결)."""
    step: str
    content: str            # 이 지원자의 경험 기록에서 가져온 구체적 내용


class InterviewQuestion(BaseModel):
    question: str
    qtype: QuestionType
    intent: str = ""
    related_experience_ids: list[int] = []
    related_requirement_ids: list[str] = []
    keywords: list[str] = []
    answer_guide: str = ""                  # 한 줄 답변 전략
    answer_steps: list[AnswerStep] = []     # 단계별로 무엇을 말할지 (경험 기록 기반)
    sample_answer: str = ""                 # 1인칭 예상 답변 초안. 기록에 없는 정보는 [대괄호]로 비움
    follow_ups: list[str] = []              # 면접관이 이어서 물을 만한 꼬리 질문
    cautions: list[str] = []                # 답변 시 주의점·보완할 정보
    unverified_numbers: list[str] = []      # 코드: 경험 기록에 없는 수치 (검증용)


class PTTopic(BaseModel):
    title: str
    basis: str = ""                                # 공고 업무 기반 / 산업 일반 이슈
    background: str = ""
    structure: list[AnswerStep] = []               # 발표 구성 (현황-문제-해결-기대효과 등)
    key_points: list[str] = []                     # 내 경험에서 끌어올 근거
    expected_questions: list[str] = []             # 발표 후 예상 질문
    time_plan: str = ""


class DiscussionTopic(BaseModel):
    title: str
    kind: str = "찬반형"                           # 찬반형 / 해결방안형
    pro_points: list[str] = []                     # 찬성 논거 (해결방안형이면 방안 A)
    con_points: list[str] = []                     # 반대 논거 (해결방안형이면 방안 B)
    strategy: str = ""                             # 이 지원자에게 맞는 역할·발언 전략
    good_behaviors: list[str] = []                 # 평가에서 좋게 보는 행동
    avoid: list[str] = []                          # 피해야 할 행동


class SituationCase(BaseModel):
    situation: str
    evaluates: str = ""                            # 무엇을 평가하는지
    answer_steps: list[AnswerStep] = []
    sample_answer: str = ""
    unverified_numbers: list[str] = []


class FormatTips(BaseModel):
    format: InterviewFormatName
    tips: list[str] = []


class InterviewSet(BaseModel):
    formats_used: list[str] = []                   # 코드: 이번에 준비한 면접 방식
    questions: list[InterviewQuestion] = []
    pt_topics: list[PTTopic] = []
    discussion_topics: list[DiscussionTopic] = []
    situation_cases: list[SituationCase] = []
    format_tips: list[FormatTips] = []
    general_tips: list[str] = []
    warnings: list[str] = []


# ---------------------------------------------------------------------------
# 기업 리서치 (인재상 · 최신 뉴스 · 사회 이슈)
# ---------------------------------------------------------------------------
class NewsItem(BaseModel):
    id: str
    kind: Literal["기업", "업계", "사회"]
    title: str
    source: str = ""
    published: str = ""
    link: str = ""
    query: str = ""


class ValueGuide(BaseModel):
    value: str                                     # 인재상 항목 (원문)
    meaning: str = ""                              # 이 기업·직무에서 이 인재상이 뜻하는 행동
    experience_ids: list[int] = []
    evidence: str = ""                             # 경험 기록 원문 인용
    resume_sentence: str = ""                      # 자기소개서 문장 예시
    interview_tip: str = ""
    verified: bool = True                          # 코드: 근거가 경험 기록에 있는지


class IssueBrief(BaseModel):
    kind: Literal["기업", "업계", "사회"]
    title: str
    news_ids: list[str] = []                       # 근거가 된 뉴스 id
    summary: str = ""                              # 헤드라인 기반 요약
    why_it_matters: str = ""                       # 지원 기업·직무와의 관련성
    talking_points: list[str] = []                 # 면접에서 말할 포인트 / 찬반 관점
    expected_questions: list[str] = []


class ResearchBrief(BaseModel):
    value_source: str = ""                         # 공고 / 직접 입력
    values: list[str] = []
    value_guides: list[ValueGuide] = []
    issues: list[IssueBrief] = []
    warnings: list[str] = []
