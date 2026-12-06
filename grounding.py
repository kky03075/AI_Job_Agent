"""근거 검증 계층 (AI 출력 ↔ 실제 입력 자료 대조).

LLM이 JSON 구조를 지켰더라도 내용이 입력 자료에 근거하는지는 별도로 확인해야 합니다.
이 모듈은 AI 응답을 받은 직후 '코드'로 다음을 검사합니다.

- Agent 1: '명시' 역량의 인용문이 실제 공고에 있는지 → 없으면 verified=False + 경고
- Agent 2: 존재하지 않는 경험 id 제거, 근거 인용문이 경험 기록에 있는지 확인,
           관련성 점수를 정해진 공식으로 '코드가' 계산
- Agent 3: 모든 요구 역량이 판정됐는지, 근거 경험 id가 실제로 있는지 확인
- Agent 4: 질문 수 맞추기, 존재하지 않는 id 제거
"""
from __future__ import annotations

import re

from schemas import (NewsItem, ResearchBrief, ValueGuide, CompetencyAssessment, Experience, ExperienceMatch, GapAnalysis,
                     InterviewSet, MatchingResult, PostingAnalysis)

# ---------------------------------------------------------------------------
# 텍스트 근거 확인: 글자 2-gram 겹침 비율
# (한국어는 조사 때문에 단어 단위 비교가 어려워 글자 단위로 비교)
# ---------------------------------------------------------------------------
_NON_WORD = re.compile(r"[\s\W_]+", re.UNICODE)


def _bigrams(text: str) -> set[str]:
    t = _NON_WORD.sub("", (text or "").lower())
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) > 1 else ({t} if t else set())


def support_ratio(claim: str, source: str) -> float:
    """claim의 글자 2-gram 중 source에 존재하는 비율 (0~1)."""
    c = _bigrams(claim)
    if not c:
        return 0.0
    return len(c & _bigrams(source)) / len(c)


def is_supported(claim: str, source: str, threshold: float = 0.6) -> bool:
    return support_ratio(claim, source) >= threshold


# ---------------------------------------------------------------------------
# 관련성 점수 공식 (분석용 참고 지표, 합격 확률 아님)
# ---------------------------------------------------------------------------
LEVEL_VALUE = {"강함": 1.0, "부분": 0.5, "없음": 0.0}
CATEGORY_WEIGHT = {"필수": 1.5, "우대": 1.0}
SCORE_RULE = ("직무 관련성 점수 = Σ(역량 가중치 × 관련 수준) ÷ Σ(역량 가중치) × 100\n"
              "· 역량 가중치 = 중요도(1~5) × 구분 가중치(필수 1.5, 우대 1.0)\n"
              "· 관련 수준 = 강함 1.0, 부분 0.5, 없음 0\n"
              "· 근거 인용이 경험 기록에서 확인되지 않으면 한 단계 낮춰 계산\n"
              "※ 입력 자료 기준의 분석 참고 지표이며 합격 가능성을 뜻하지 않습니다.")


# ---------------------------------------------------------------------------
# Agent 1
# ---------------------------------------------------------------------------
def verify_posting(result: PostingAnalysis, posting_text: str, user_company: str, user_job: str) -> PostingAnalysis:
    warnings: list[str] = []
    # 1) 추론 역량은 필수 조건처럼 표시하지 않는다 (공고에 없는 자격 요건 생성 방지)
    for r in result.requirements:
        if r.source == "추론" and r.category == "필수":
            r.category = "우대"
            warnings.append(f"'{r.name}': AI 추론 역량이므로 '필수'에서 '우대(추론)'로 조정했습니다.")
    # 2) 필수 먼저, 중요도 순 정렬 후 id 부여 + '명시' 인용문이 공고에 실제로 있는지 확인
    reqs = sorted(result.requirements, key=lambda r: (r.category != "필수", r.source == "추론", -r.importance))
    for i, r in enumerate(reqs, 1):
        r.id = f"R{i}"
        if r.source == "명시" and not is_supported(r.evidence_quote, posting_text, 0.7):
            r.verified = False
            warnings.append(f"{r.id} '{r.name}': 공고 원문에서 인용문을 찾지 못했습니다. 공고를 직접 확인하세요.")
    result.requirements = reqs
    # 3) 공고에 없는 기술 스택 제거
    kept = [t for t in result.tech_stack
            if t and (t.lower() in posting_text.lower() or is_supported(t, posting_text, 0.8))]
    removed = [t for t in result.tech_stack if t not in kept]
    if removed:
        warnings.append(f"공고 원문에 없는 기술 스택을 제외했습니다: {', '.join(removed)}")
    result.tech_stack = kept
    # 4) 사용자 입력 기업명/직무와 공고 비교 (코드 기준 간단 확인)
    if user_company and result.company and not is_supported(user_company, result.company, 0.5) \
            and not is_supported(result.company, user_company, 0.5):
        result.conflicts.append(f"입력한 기업명 '{user_company}'과(와) 공고에서 확인된 기업명 '{result.company}'이(가) 다릅니다.")
    if user_company and user_company.lower() not in posting_text.lower() and not result.company:
        result.company = user_company
    if user_job and not result.job_title:
        result.job_title = user_job
    if not result.requirements:
        warnings.append("요구 역량을 추출하지 못했습니다. 지원 자격·우대사항 내용을 함께 입력해 보세요.")
    result.conflicts = list(dict.fromkeys(result.conflicts))
    warnings += _verify_formats(result, posting_text)
    warnings += _verify_screening(result, posting_text)
    result.warnings = warnings
    return result


def fmt_points(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


def _points_in_quote(points: float, quote: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(fmt_points(points))}(?![\d])", quote or "") is not None


def _verify_formats(result: PostingAnalysis, posting_text: str) -> list[str]:
    """면접 방식: 공고 원문 근거가 없으면 제외, 같은 방식은 하나로 합친다."""
    warnings, merged = [], {}
    for f in result.interview_formats:
        if not is_supported(f.evidence_quote, posting_text, 0.7):
            warnings.append(f"면접 방식 '{f.name}'은(는) 공고 원문에서 근거를 찾지 못해 제외했습니다.")
            continue
        if f.name in merged:
            prev = merged[f.name]
            if f.detail and f.detail not in prev.detail:
                prev.detail = ", ".join(x for x in (prev.detail, f.detail) if x)
        else:
            merged[f.name] = f
    result.interview_formats = list(merged.values())
    return warnings


def _verify_screening(result: PostingAnalysis, posting_text: str) -> list[str]:
    """가산점 표: 원문 줄과 점수가 공고에 실제로 있는지 확인. 확인되지 않은 항목은 계산에서 제외된다."""
    sc = result.screening
    if not sc.rules:
        sc.found = False
        return []
    warnings = []
    for i, r in enumerate(sc.rules, 1):
        r.id = f"S{i}"
        r.test = normalize_test(r.test)
        if not (is_supported(r.evidence_quote, posting_text, 0.7) and _points_in_quote(r.points, r.evidence_quote)):
            r.verified = False
            warnings.append(f"가산점 항목 '{r.item}'({fmt_points(r.points)}점)을 공고 원문에서 확인하지 못해 점수 계산에서 제외했습니다.")
    sc.caps = [c for c in sc.caps if _points_in_quote(c.cap, c.evidence_quote)
               and is_supported(c.evidence_quote, posting_text, 0.7)]
    sc.found = any(r.verified for r in sc.rules)
    if sc.cutoff is not None and not (_points_in_quote(sc.cutoff, sc.cutoff_quote)
                                      and is_supported(sc.cutoff_quote, posting_text, 0.7)):
        warnings.append(f"공고의 합격 기준 점수({fmt_points(sc.cutoff)}점)를 원문에서 확인하지 못해 사용하지 않습니다.")
        sc.cutoff, sc.cutoff_quote = None, ""
    if sc.cutoff_note and not is_supported(sc.cutoff_note, posting_text, 0.5):
        sc.cutoff_note = ""
    return warnings


_TEST_ALIASES = {
    "TOEIC Speaking": ["toeicspeaking", "토익스피킹", "토스"],
    "TOEIC": ["toeic", "토익"],
    "TEPS": ["teps", "텝스"],
    "TOEFL": ["toefl", "토플"],
    "OPIc": ["opic", "오픽"],
}


def normalize_test(name: str) -> str:
    key = re.sub(r"\s+", "", (name or "").lower())
    for canon, keys in _TEST_ALIASES.items():   # Speaking을 먼저 확인
        if key in keys:
            return canon
    return name or ""


# ---------------------------------------------------------------------------
# Agent 2
# ---------------------------------------------------------------------------
_DOWNGRADE = {"강함": "부분", "부분": "없음", "없음": "없음"}


def verify_matching(result: MatchingResult, posting: PostingAnalysis,
                    experiences: list[Experience]) -> MatchingResult:
    warnings: list[str] = []
    exp_by_id = {e.id: e for e in experiences}
    req_map = posting.req_map()
    seen: set[int] = set()
    kept = []
    dropped_tf = 0
    for em in result.experiences:
        if em.experience_id not in exp_by_id:
            warnings.append(f"존재하지 않는 경험 id {em.experience_id}에 대한 AI 결과를 제외했습니다.")
            continue
        if em.experience_id in seen:
            continue
        seen.add(em.experience_id)
        source = exp_by_id[em.experience_id].full_text()
        clean = []
        for m in em.matches:
            if m.requirement_id not in req_map:
                continue
            if m.level != "없음" and not is_supported(m.evidence, source, 0.6):
                m.verified = False
            clean.append(m)
        em.matches = clean
        em.score = compute_score(em, req_map)
        # 전이 가능 역량: 근거가 경험 기록에 없으면 제외 (억지 연결·환각 방지)
        good = []
        for t in em.transferable:
            if t.requirement_id and t.requirement_id not in req_map:
                t.requirement_id = ""
            if not t.evidence.strip() or not is_supported(t.evidence, source, 0.6):
                dropped_tf += 1
                continue
            good.append(t)
        em.transferable = good[:3]
        em.relevance_type = classify_relevance(em)
        kept.append(em)
    # AI가 빠뜨린 경험은 0점으로 추가해 '전체 경험별 관련성'이 빠지지 않게 함
    for e in experiences:
        if e.id not in seen:
            kept.append(ExperienceMatch(experience_id=e.id, recommendation_reason="AI 응답에 포함되지 않아 관련 근거 없음으로 처리했습니다."))
            warnings.append(f"경험 '{e.title}'이(가) AI 응답에서 누락되어 0점으로 처리했습니다.")
    kept.sort(key=lambda x: -x.score)
    for i, em in enumerate(kept, 1):
        em.rank = i
    unverified = sum(1 for em in kept for m in em.matches if not m.verified)
    if unverified:
        warnings.append(f"경험 기록에서 확인되지 않은 근거 {unverified}건은 한 단계 낮춰 점수에 반영했습니다.")
    result.experiences = kept
    result.top3 = [em.experience_id for em in kept if em.score > 0][:3]
    if dropped_tf:
        warnings.append(f"경험 기록에서 근거를 찾지 못한 '살릴 수 있는 역량' {dropped_tf}건을 제외했습니다.")
    result.warnings = warnings
    return result


DIRECT_THRESHOLD = 40.0  # 이 점수 이상이면 '직무 직접 관련'


def classify_relevance(em) -> str:
    """직무 직접 관련(점수 40 이상) / 간접 활용 가능(살릴 역량 있음) / 연결 근거 부족."""
    if em.score >= DIRECT_THRESHOLD:
        return "직무 직접 관련"
    if em.transferable:
        return "간접 활용 가능"
    return "연결 근거 부족"


def compute_score(em, req_map) -> float:
    total_w = 0.0
    got = 0.0
    best: dict[str, float] = {}
    for m in em.matches:
        level = m.level if m.verified else _DOWNGRADE[m.level]
        best[m.requirement_id] = max(best.get(m.requirement_id, 0.0), LEVEL_VALUE[level])
    for rid, r in req_map.items():
        w = r.importance * CATEGORY_WEIGHT[r.category]
        total_w += w
        got += w * best.get(rid, 0.0)
    return round(got / total_w * 100, 1) if total_w else 0.0


# ---------------------------------------------------------------------------
# Agent 3
# ---------------------------------------------------------------------------
def verify_gap(result: GapAnalysis, posting: PostingAnalysis, experiences: list[Experience]) -> GapAnalysis:
    warnings: list[str] = []
    valid_exp = {e.id for e in experiences}
    req_map = posting.req_map()
    by_req: dict[str, CompetencyAssessment] = {}
    for a in result.assessments:
        if a.requirement_id not in req_map or a.requirement_id in by_req:
            continue
        bad = [i for i in a.related_experience_ids if i not in valid_exp]
        if bad:
            a.related_experience_ids = [i for i in a.related_experience_ids if i in valid_exp]
            warnings.append(f"{a.requirement_id}: 존재하지 않는 경험 id {bad}를 근거에서 제외했습니다.")
        # 경험 근거라고 했는데 실제 경험 id가 없으면 판정을 낮춘다
        if a.status == "확인됨" and a.evidence_source in ("경험", "경험+직접입력") and not a.related_experience_ids:
            a.status = "추가확인필요"
            warnings.append(f"{a.requirement_id}: 근거 경험이 지정되지 않아 '추가확인필요'로 조정했습니다.")
        by_req[a.requirement_id] = a
    for rid in req_map:
        if rid not in by_req:
            by_req[rid] = CompetencyAssessment(requirement_id=rid, status="미확인", evidence="AI 응답에서 누락된 역량입니다.",
                                               priority=4 if req_map[rid].category == "필수" else 2,
                                               action="해당 역량 관련 경험이 있다면 경험 라이브러리에 추가하세요.")
            warnings.append(f"{rid}: AI 응답에서 누락되어 '미확인'으로 처리했습니다.")
    result.assessments = [by_req[rid] for rid in req_map]
    result.warnings = warnings
    return result


# ---------------------------------------------------------------------------
# Agent 4
# ---------------------------------------------------------------------------
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_BRACKET = re.compile(r"\[[^\]]*\]")


def unsupported_numbers(answer: str, source: str) -> list[str]:
    """예상 답변 속 수치 중 입력 자료에 없는 것을 찾는다. [대괄호] 빈칸 안의 숫자는 제외."""
    src_nums = {n.replace(",", "") for n in _NUM.findall(source)}
    found = _NUM.findall(_BRACKET.sub("", answer))
    return list(dict.fromkeys(n for n in found if n.replace(",", "") not in src_nums))


def verify_interview(result: InterviewSet, posting: PostingAnalysis, experiences: list[Experience],
                     n_questions: int, formats: list[str] | None = None) -> InterviewSet:
    formats = formats or ["개별 면접"]
    result.formats_used = list(formats)
    # 선택하지 않은 방식의 자료는 비운다
    if "PT 면접" not in formats:
        result.pt_topics = []
    if "토론 면접" not in formats:
        result.discussion_topics = []
    if "상황 면접" not in formats:
        result.situation_cases = []
    result.format_tips = [t for t in result.format_tips if t.format in formats]
    warnings: list[str] = []
    valid_exp = {e.id for e in experiences}
    valid_req = set(posting.req_map())
    source = "\n".join([e.full_text() + "\n" + e.period for e in experiences]
                       + [r.evidence_quote for r in posting.requirements] + posting.main_tasks)
    for q in result.questions:
        q.related_experience_ids = [i for i in q.related_experience_ids if i in valid_exp]
        q.related_requirement_ids = [i for i in q.related_requirement_ids if i in valid_req]
        bad = unsupported_numbers(q.sample_answer + " " + " ".join(s.content for s in q.answer_steps), source)
        if bad:
            q.unverified_numbers = bad
            q.cautions.insert(0, f"예상 답변의 수치 {', '.join(bad)}은(는) 경험 기록에 없습니다. "
                                 "실제 값으로 고치거나 빼고 말하세요.")
            warnings.append(f"'{q.question[:30]}…' 예상 답변에 기록에 없는 수치({', '.join(bad)})가 있어 표시했습니다.")
    for c in result.situation_cases:
        bad = unsupported_numbers(c.sample_answer, source)
        if bad:
            c.unverified_numbers = bad
            warnings.append(f"상황 면접 예상 답변에 기록에 없는 수치({', '.join(bad)})가 있어 표시했습니다.")
    for name, items in (("PT 면접", result.pt_topics), ("토론 면접", result.discussion_topics),
                        ("상황 면접", result.situation_cases)):
        if name in formats and not items:
            warnings.append(f"{name} 준비 자료가 생성되지 않았습니다. '면접 질문 생성'을 다시 눌러 보세요.")
    if len(result.questions) > n_questions:
        result.questions = result.questions[:n_questions]
    elif n_questions and len(result.questions) < n_questions:
        warnings.append(f"요청한 {n_questions}개 중 {len(result.questions)}개 질문이 생성되었습니다.")
    result.warnings = warnings
    return result



# ---------------------------------------------------------------------------
# 기업 리서치
# ---------------------------------------------------------------------------
def verify_research(result: ResearchBrief, values: list[str], experiences: list[Experience],
                    news: list[NewsItem]) -> ResearchBrief:
    warnings: list[str] = []
    exp_by_id = {e.id: e for e in experiences}
    news_by_id = {n.id: n for n in news}
    # 인재상: 입력한 인재상 순서대로 하나씩, 근거 경험 확인
    by_value = {}
    for g in result.value_guides:
        match = next((v for v in values if v == g.value or is_supported(g.value, v, 0.7)), None)
        if match is None or match in by_value:
            continue
        g.value = match
        g.experience_ids = [i for i in g.experience_ids if i in exp_by_id]
        if g.evidence:
            src = "\n".join(exp_by_id[i].full_text() for i in g.experience_ids)
            if not g.experience_ids or not is_supported(g.evidence, src, 0.6):
                g.verified = False
                warnings.append(f"인재상 '{match[:20]}'의 근거 문장을 경험 기록에서 찾지 못했습니다.")
                g.evidence, g.experience_ids = "", []
        by_value[match] = g
    result.value_guides = [by_value.get(v) or ValueGuide(value=v, meaning="", interview_tip="이 인재상과 연결할 경험을 경험 라이브러리에 기록해 보세요.")
                           for v in values]
    # 이슈: 실제 뉴스 id가 있어야 함, 종류도 뉴스에 맞춤
    kept = []
    for it in result.issues:
        it.news_ids = [i for i in it.news_ids if i in news_by_id]
        if not it.news_ids:
            warnings.append(f"근거 뉴스가 없는 이슈 '{it.title[:20]}'을(를) 제외했습니다.")
            continue
        kinds = {news_by_id[i].kind for i in it.news_ids}
        if it.kind not in kinds:
            it.kind = sorted(kinds)[0]
        kept.append(it)
    result.issues = kept
    result.values = values
    result.warnings = warnings
    return result
