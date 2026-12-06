"""분석 결과 내보내기 (Markdown / JSON)."""
from __future__ import annotations

import json
from datetime import datetime

from grounding import SCORE_RULE
from schemas import Experience


def gap_headline(g, rm) -> tuple[str, str]:
    req = [a for a in g.assessments if rm[a.requirement_id].category == "필수"]
    ok_req = sum(1 for a in req if a.status == "확인됨")
    part = sum(1 for a in g.assessments if a.status == "추가확인필요")
    none = sum(1 for a in g.assessments if a.status == "미확인")
    if req and ok_req == len(req):
        big = f"필수 역량 {len(req)}개를 모두 경험으로 증명할 수 있어요."
    elif req:
        big = f"필수 역량 {len(req)}개 중 {ok_req}개는 경험으로 증명돼요."
    else:
        big = f"요구 역량 {len(g.assessments)}개 중 {sum(1 for a in g.assessments if a.status == '확인됨')}개가 경험으로 증명돼요."
    parts = []
    if part:
        parts.append(f"{part}개는 경험 기록을 구체화하면 되고")
    if none:
        parts.append(f"{none}개는 아직 근거가 없어요")
    sub = (", ".join(parts) + ".") if parts else "추가로 보완할 역량이 없어요. 면접에서 근거 경험을 자신 있게 활용하세요."
    return big, sub


def to_json(results: dict, experiences: list[Experience]) -> str:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "notice": "직무 관련성 점수는 입력 자료 기준 분석 참고 지표이며 합격 가능성이 아닙니다.",
        "experiences": [e.model_dump() for e in experiences],
        **{stage: res.model_dump() for stage, res in results.items()},
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def to_markdown(results: dict, experiences: list[Experience], skills=None, held: set[str] | None = None,
                research=None, cutoff: tuple[float, float] | None = None) -> str:
    titles = {e.id: e.title for e in experiences}
    L: list[str] = ["# AI 취업 준비 Agent 분석 결과", f"_생성: {datetime.now():%Y-%m-%d %H:%M}_", ""]
    p = results.get("posting")
    if p:
        L += [f"## 1. 채용공고 분석 — {p.company} / {p.job_title}", "", p.summary, "", "### 주요 담당 업무"]
        L += [f"- {t}" for t in p.main_tasks] + ["", "### 요구 역량", "",
              "| ID | 역량 | 구분 | 출처 | 중요도 | 공고 근거 |", "|---|---|---|---|---|---|"]
        for r in p.requirements:
            src = r.source + ("" if r.verified else " ⚠원문 미확인")
            L.append(f"| {r.id} | {r.name} | {r.category} | {src} | {r.importance} | {r.evidence_quote} |")
        if p.tech_stack:
            L += ["", f"**기술 스택:** {', '.join(p.tech_stack)}"]
        if p.core_values:
            L += ["", f"**인재상·공통 역량:** {', '.join(p.core_values)}"]
        L += ["", f"**기업 유형:** {p.org_type}"]
        if p.interview_formats:
            L += [f"**면접 방식:** " + ", ".join(f.name + (f"({f.detail})" if f.detail else "") for f in p.interview_formats)]
        if p.inferred_notes:
            L += ["", "### AI 추론 참고사항 (공고에 명시되지 않음)"] + [f"- {n}" for n in p.inferred_notes]
        if p.conflicts:
            L += ["", "### 입력 정보 충돌"] + [f"- {c}" for c in p.conflicts]
        L.append("")
    if p and p.screening.found:
        from grounding import fmt_points
        from screening import auto_held, compute, headline
        if held is None and skills is not None:
            held = {k for k, v in auto_held(p.screening, skills).items() if v}
        rep = compute(p.screening, held or set())
        big, sub = headline(rep)
        L += ["## 서류 가산점", "", f"**{big}** — {sub}", "", "| 분야 | 항목 | 배점 | 충족 |", "|---|---|---|---|"]
        L += [f"| {r.category} | {r.item} | {fmt_points(r.points)} | {'✔' if r.id in (held or set()) else ''} |"
              for r in p.screening.rules if r.verified]
        if cutoff is not None:
            from screening import target_analysis
            t = target_analysis(p.screening, held or set(), cutoff[0], cutoff[1])
            L += ["", f"**합격선 {fmt_points(t.cutoff)}점 / 안정권 {fmt_points(t.target)}점 → {t.status}** "
                      f"(합격선까지 {fmt_points(t.need_cutoff)}점, 안정권까지 {fmt_points(t.need_target)}점 필요)"]
            L += [f"- 도달 방법: {' + '.join(r.item for r in rs)} → {fmt_points(sc)}점" for rs, sc in t.paths]
        if rep.improvements:
            L += ["", "**보완하면 오르는 점수**"] + [f"- {r.item}: +{fmt_points(g)}점" for r, g in rep.improvements[:5]]
        L += ["", "> 공고에서 추출한 기준으로 계산한 참고 점수입니다. 최종 기준은 기관 공고문 원문으로 확인하세요.", ""]
    m = results.get("matching")
    if m:
        L += ["## 2. 경험 매칭", "", "> " + SCORE_RULE.replace("\n", "\n> "), ""]
        for em in m.experiences:
            star = " ⭐ TOP 3" if em.experience_id in m.top3 else ""
            L += [f"### {em.rank}. {titles.get(em.experience_id, em.experience_id)} — {em.score}점{star} ({em.relevance_type})",
                  f"- 추천 이유: {em.recommendation_reason}",
                  f"- 관련 역량: {', '.join(em.related_competencies) or '-'}"]
            L += [f"- 강조 포인트: {pt}" for pt in em.emphasis_points]
            L.append("")
        tf = [(em, t) for em in m.experiences for t in em.transferable if em.relevance_type != "직무 직접 관련"]
        if tf:
            L += ["### 직무 외 경험에서 살릴 역량", "", "| 경험 | 살릴 역량 | 공고 연결 | 근거(경험 기록) | 활용 방법 |",
                  "|---|---|---|---|---|"]
            L += [f"| {titles.get(em.experience_id, '')} | {t.competency} | {t.target} | {t.evidence} | {t.how_to_use} |"
                  for em, t in tf]
            L.append("")
    g = results.get("gap")
    if g and p:
        rm = p.req_map()
        big, sub = gap_headline(g, rm)
        L += ["## 3. 역량 분석", "", f"**{big}** {sub}", "", g.summary, "", "| 역량 | 판정 | 근거 출처 | 근거 | 우선순위 | 실천 방안 |",
              "|---|---|---|---|---|---|"]
        for a in sorted(g.assessments, key=lambda x: -x.priority):
            L.append(f"| {rm[a.requirement_id].name} | {a.status} | {a.evidence_source} | {a.evidence} | {a.priority} | {a.action} |")
        L += ["", "> '미확인'은 역량이 없다는 뜻이 아니라 등록된 정보에서 근거를 찾지 못했다는 뜻입니다.", ""]
        if g.learning_directions:
            L += ["### 추천 학습 방향"] + [f"- **{d.competency}**: {d.direction} ({d.resource_type})" for d in g.learning_directions]
        if g.project_suggestions:
            L += ["", "### 추가 프로젝트·활동 제안"] + [f"- **{s.title}**: {s.description}" for s in g.project_suggestions]
        L.append("")
    iv = results.get("interview")
    if iv:
        L += ["## 4. 면접 준비 (" + ", ".join(iv.formats_used or ["개별 면접"]) + ")", ""]
        for i, q in enumerate(iv.questions, 1):
            rel = ", ".join(titles.get(x, str(x)) for x in q.related_experience_ids) or "-"
            L += [f"### Q{i}. {q.question}", f"- 유형: {q.qtype} · 관련 경험: {rel}", f"- 질문 의도: {q.intent}",
                  f"- 답변 전략: {q.answer_guide}"]
            if q.answer_steps:
                L += ["", "**답변 구성**"] + [f"- {s_.step}: {s_.content}" for s_ in q.answer_steps]
            if q.sample_answer:
                L += ["", "**예상 답변** (대괄호는 직접 채울 부분)", "", "> " + q.sample_answer]
            if q.follow_ups:
                L += ["", "**예상 꼬리 질문**"] + [f"- {f_}" for f_ in q.follow_ups]
            if q.cautions:
                L += ["", "**주의할 점**"] + [f"- {c}" for c in q.cautions]
            L.append("")
        for t in iv.pt_topics:
            L += [f"### [PT 면접] {t.title}", f"- 근거: {t.basis}", t.background, ""]
            L += [f"- {x.step}: {x.content}" for x in t.structure]
            L += ["", "**발표 후 예상 질문**"] + [f"- {q}" for q in t.expected_questions] + [""]
        for t in iv.discussion_topics:
            L += [f"### [토론 면접] {t.title} ({t.kind})", "**논거 1**"] + [f"- {x}" for x in t.pro_points]
            L += ["**논거 2**"] + [f"- {x}" for x in t.con_points] + [f"- 나의 전략: {t.strategy}", ""]
        for c in iv.situation_cases:
            L += [f"### [상황 면접] {c.situation}", f"- 평가 요소: {c.evaluates}"]
            L += [f"- {x.step}: {x.content}" for x in c.answer_steps] + ["", "> " + c.sample_answer, ""]
        if iv.general_tips:
            L += ["### 면접 준비 팁"] + [f"- {t}" for t in iv.general_tips]
    if research is not None:
        titles_ = {e.id: e.title for e in experiences}
        L += ["", "## 기업 리서치", "", f"### 인재상 ({research.value_source})"]
        for g in research.value_guides:
            L += [f"- **{g.value}** — {g.meaning}",
                  f"  - 연결 경험: {', '.join(titles_.get(i, '') for i in g.experience_ids) or '-'}",
                  f"  - 자기소개서 예시: {g.resume_sentence}"]
        for kind in ("기업", "업계", "사회"):
            items = [i for i in research.issues if i.kind == kind]
            if items:
                L += ["", f"### {kind} 이슈"]
                for i in items:
                    L += [f"- **{i.title}** — {i.summary}", f"  - 관련성: {i.why_it_matters}"]
                    L += [f"  - 예상 질문: {q}" for q in i.expected_questions]
        L += ["", "> 이슈 요약은 뉴스 제목 기반입니다. 면접 전 기사 원문으로 확인하세요."]
    return "\n".join(L)
