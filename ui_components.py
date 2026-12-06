"""분석 결과 표시 및 시각화 (Streamlit 컴포넌트)."""
from __future__ import annotations

import re
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import STAGE_LABELS
from grounding import SCORE_RULE
from report import gap_headline as _gap_headline
from schemas import Experience, GapAnalysis, InterviewSet, MatchingResult, PostingAnalysis

INK = "#1E3A5F"
REL_COLOR = {"직무 직접 관련": "#1E3A5F", "간접 활용 가능": "#6C9BC4", "연결 근거 부족": "#C3CBD4"}
STATUS_COLOR = {"확인됨": "#2F855A", "추가확인필요": "#C68A12", "미확인": "#8A96A3"}
STATUS_LABEL = {"확인됨": "보유 근거 확인", "추가확인필요": "추가 확인 필요", "미확인": "입력 자료에서 미확인"}

CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
html, body, [class*="css"], .stMarkdown, button, input, textarea {
  font-family: 'Pretendard', -apple-system, 'Malgun Gothic', sans-serif !important; }
h1, h2, h3 { letter-spacing: -0.02em; }
.block-container { padding-top: 2rem; max-width: 1150px; }
.card { border: 1px solid rgba(30,58,95,.16); border-radius: 10px; padding: 1rem 1.15rem;
        margin-bottom: .75rem; background: rgba(30,58,95,.03); }
.card h4 { margin: 0 0 .35rem 0; font-size: 1.02rem; }
.card .meta, .meta { color: #6b7785; font-size: .85rem; }
.tag { display: inline-block; padding: .1rem .5rem; margin: .12rem .2rem .12rem 0; border-radius: 999px;
       font-size: .8rem; border: 1px solid rgba(30,58,95,.25); }
.tag.req { background: #1E3A5F; color: #fff; border-color: #1E3A5F; }
.tag.pref { background: transparent; }
.tag.inf { border-style: dashed; color: #6b7785; }
.status { font-weight: 600; font-size: .82rem; padding: .1rem .5rem; border-radius: 6px; color: #fff; }
.score { font-size: 1.6rem; font-weight: 700; color: #1E3A5F; line-height: 1; }
.steps { display: flex; gap: .4rem; margin: .4rem 0 1rem 0; flex-wrap: wrap; }
.step { flex: 1; min-width: 120px; padding: .5rem .7rem; border-radius: 8px; font-size: .85rem;
        border: 1px solid rgba(30,58,95,.18); }
.step.done { background: #1E3A5F; color: #fff; border-color: #1E3A5F; }
.step.cached { background: rgba(30,58,95,.12); }
.step.running { border: 2px solid #1E3A5F; font-weight: 600; }
.step.error { background: #9B2C2C; color: #fff; }
.quote { border-left: 3px solid rgba(30,58,95,.35); padding-left: .6rem; color: #4a5562; font-size: .88rem; }
.headline { border-radius: 12px; padding: 1.1rem 1.3rem; margin: .2rem 0 1rem 0;
            background: #1E3A5F; color: #fff; }
.headline .big { font-size: 1.35rem; font-weight: 700; line-height: 1.45; letter-spacing: -0.02em; }
.headline .sub { margin-top: .45rem; font-size: .95rem; opacity: .9; }
.bucket { border-radius: 10px; padding: .9rem 1rem; height: 100%; border: 1px solid rgba(30,58,95,.14); }
.bucket h4 { margin: 0 0 .15rem 0; font-size: 1rem; }
.bucket .hint { font-size: .8rem; color: #6b7785; margin-bottom: .5rem; }
.bucket ul { margin: 0; padding-left: 1.1rem; }
.bucket li { margin: .3rem 0; font-size: .9rem; line-height: 1.4; }
.bucket li small { color: #6b7785; }
.todo { display: flex; gap: .8rem; align-items: flex-start; padding: .7rem .9rem; margin-bottom: .5rem;
        border-radius: 10px; border: 1px solid rgba(30,58,95,.14); }
.todo .n { flex: none; width: 1.7rem; height: 1.7rem; border-radius: 50%; background: #1E3A5F; color: #fff;
           display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: .9rem; }
.todo b { display: block; margin-bottom: .1rem; }
.todo span { font-size: .88rem; color: #3c4653; }
.answer { background: rgba(30,58,95,.05); border-radius: 10px; padding: .9rem 1.1rem; line-height: 1.75;
          font-size: .95rem; }
.answer mark { background: #FCE9B2; padding: 0 .2rem; border-radius: 3px; }
.stepline { display: grid; grid-template-columns: 6.5rem 1fr; gap: .25rem .8rem; font-size: .9rem; margin: .3rem 0 .8rem 0; }
.stepline .k { font-weight: 600; color: #1E3A5F; }
.strategy { font-size: .9rem; color: #3c4653; margin: .2rem 0 .4rem 0; }
.tf { border: 1px solid rgba(30,58,95,.14); border-left: 4px solid #6C9BC4; border-radius: 10px;
      padding: .85rem 1rem; margin-bottom: .7rem; }
.tf h4 { margin: 0 0 .1rem 0; font-size: 1rem; }
.tf .row { margin-top: .6rem; }
.tf .comp { font-weight: 700; color: #1E3A5F; }
.tf .arrow { color: #6b7785; font-size: .88rem; }
.tf .use { font-size: .88rem; margin-top: .25rem; }
.relbadge { display: inline-block; font-size: .75rem; padding: .05rem .45rem; border-radius: 6px; color: #fff; }
.headline .bar { margin-top: .7rem; height: 8px; border-radius: 99px; background: rgba(255,255,255,.25); overflow: hidden; }
.headline .bar div { height: 100%; background: #fff; border-radius: 99px; }
.gauge { position: relative; height: 34px; margin: 1.6rem 0 2.2rem 0; }
.gauge .track { position: absolute; top: 12px; left: 0; right: 0; height: 10px; border-radius: 99px; background: #E6EBF0; }
.gauge .fill { position: absolute; top: 12px; left: 0; height: 10px; border-radius: 99px; }
.gauge .mark { position: absolute; top: 2px; width: 2px; height: 30px; background: #1C2430; }
.gauge .mark span { position: absolute; top: -1.35rem; left: 50%; transform: translateX(-50%); white-space: nowrap;
                    font-size: .78rem; color: #3c4653; }
.gauge .mark.stable { background: #2F855A; }
.gauge .mark.stable span { top: auto; bottom: -1.45rem; color: #2F855A; font-weight: 600; }
.gauge .me { position: absolute; top: 5px; width: 24px; height: 24px; margin-left: -12px; border-radius: 50%;
             border: 3px solid #fff; box-shadow: 0 0 0 1px rgba(0,0,0,.15); }
.status-line { font-size: 1.1rem; font-weight: 700; margin: .2rem 0 .3rem 0; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def tags(items, cls: str = "") -> str:
    return "".join(f'<span class="tag {cls}">{escape(str(i))}</span>' for i in items if str(i).strip())


def status_badge(status: str) -> str:
    return f'<span class="status" style="background:{STATUS_COLOR[status]}">{STATUS_LABEL[status]}</span>'


def step_tracker(states: dict[str, str]) -> str:
    """states: stage -> pending/running/done/cached/error"""
    icon = {"pending": "○", "running": "◐", "done": "●", "cached": "↺", "error": "✕"}
    html = []
    for i, (stage, label) in enumerate(STAGE_LABELS.items(), 1):
        s = states.get(stage, "pending")
        extra = {"cached": " (재사용)", "running": " 중", "error": " 실패"}.get(s, "")
        html.append(f'<div class="step {s}">{icon[s]} {i}. {label}{extra}</div>')
    return '<div class="steps">' + "".join(html) + "</div>"


def show_warnings(warnings: list[str], title: str = "근거 검증 알림") -> None:
    if warnings:
        with st.expander(f"⚠️ {title} ({len(warnings)}건)"):
            for w in warnings:
                st.write("- " + w)


# ---------------------------------------------------------------------------
def render_posting(p: PostingAnalysis) -> None:
    st.markdown(f"### {escape(p.company or '기업명 미상')} · {escape(p.job_title or '직무 미상')}")
    if p.summary:
        st.write(p.summary)
    for c in p.conflicts:
        st.warning("입력 정보 확인: " + c)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**주요 담당 업무**")
        for t in p.main_tasks or ["(추출된 업무 없음)"]:
            st.markdown(f"- {t}")
    with c2:
        st.markdown("**기술 스택 · 핵심 키워드**")
        st.markdown(tags(p.tech_stack, "req") + "<br>" + tags(p.keywords), unsafe_allow_html=True)

    info = [p.org_type] if p.org_type != "미상" else []
    info += [f.name + (f" ({f.detail})" if f.detail else "") for f in p.interview_formats]
    if info:
        st.markdown("**기업 유형 · 면접 방식** " + tags(info[:1], "req") + tags(info[1:]), unsafe_allow_html=True)
    if p.screening.found:
        st.caption(f"서류 가산점 기준 {sum(r.verified for r in p.screening.rules)}개 항목을 찾았습니다. '④ 서류 가산점' 탭에서 내 점수를 확인하세요.")
    if p.core_values:
        st.markdown("**인재상·공통 역량** " + tags(p.core_values, "pref"), unsafe_allow_html=True)
    st.markdown("**요구 역량** — 채운 태그는 필수, 테두리 태그는 우대, 점선은 AI 추론")
    st.markdown(" ".join(
        tags([f"{r.id} {r.name}"], "req" if r.category == "필수" else ("inf" if r.source == "추론" else "pref"))
        for r in p.requirements), unsafe_allow_html=True)
    if p.requirements:
        df = pd.DataFrame([{"ID": r.id, "역량": r.name, "구분": r.category,
                            "출처": "공고 명시" if r.source == "명시" else "AI 추론",
                            "원문 확인": "✔" if r.verified else "⚠ 미확인", "중요도": "★" * r.importance,
                            "공고 근거": r.evidence_quote, "판단 이유": r.reason} for r in p.requirements])
        st.dataframe(df, hide_index=True, width="stretch")
    if p.inferred_notes:
        with st.expander("AI 추론 참고사항 (공고에 명시되지 않은 내용)"):
            for n in p.inferred_notes:
                st.write("- " + n)
    show_warnings(p.warnings)


def rel_badge(rel: str) -> str:
    fg = "#1C2430" if rel == "연결 근거 부족" else "#fff"
    return f"<span class='relbadge' style='background:{REL_COLOR[rel]};color:{fg}'>{rel}</span>"


def transferable_html(em, title: str, exp_type: str) -> str:
    rows = "".join(
        f"<div class='row'><span class='comp'>{escape(t.competency)}</span> "
        f"<span class='arrow'>→ {escape(t.target)}</span>"
        f"<div class='quote' style='margin-top:.25rem'>{escape(t.evidence)}</div>"
        f"<div class='use'>💬 {escape(t.how_to_use)}</div></div>" for t in em.transferable)
    return (f"<div class='tf'><div class='meta'>{escape(exp_type)} · {rel_badge(em.relevance_type)}</div>"
            f"<h4>{escape(title)}</h4>{rows}</div>")


def render_matching(m: MatchingResult, p: PostingAnalysis, experiences: list[Experience]) -> None:
    exp_by_id = {e.id: e for e in experiences}
    rm = p.req_map()
    if m.overall_comment:
        st.write(m.overall_comment)
    st.caption("점수 기준: " + SCORE_RULE.replace("\n", " "))
    if not m.top3:
        st.info("요구 역량과 관련된 경험을 찾지 못했습니다. 경험의 기술·역할·성과를 더 구체적으로 기록해 보세요.")
    cols = st.columns(3)
    for i, eid in enumerate(m.top3):
        em = next(x for x in m.experiences if x.experience_id == eid)
        e = exp_by_id[eid]
        with cols[i]:
            strong = [rm[x.requirement_id].name for x in em.matches if x.level == "강함" and x.requirement_id in rm]
            st.markdown(f"""<div class="card"><div class="meta">추천 {i + 1}위 · {escape(e.exp_type)}</div>
<h4>{escape(e.title)}</h4><div class="score">{em.score:.0f}<span class="meta"> / 100</span></div>
<p style="font-size:.88rem;margin:.5rem 0">{escape(em.recommendation_reason)}</p>
{tags(strong or em.related_competencies)}</div>""", unsafe_allow_html=True)

    # 직무와 달라도 살릴 수 있는 경험
    indirect = [em for em in m.experiences if em.relevance_type == "간접 활용 가능"]
    st.markdown("#### 직무와 달라도 살릴 수 있는 경험")
    if indirect:
        st.caption("직무와 직접 관련은 적지만, 공고의 요구 역량·업무·인재상과 연결해 활용할 수 있는 경험입니다. "
                   "근거는 경험 기록에서 그대로 가져왔습니다.")
        cols2 = st.columns(2)
        for i, em in enumerate(indirect):
            e = exp_by_id[em.experience_id]
            cols2[i % 2].markdown(transferable_html(em, e.title, e.exp_type), unsafe_allow_html=True)
    else:
        st.caption("직무 외 경험에서 연결할 역량을 찾지 못했습니다. 아르바이트·봉사·동아리 경험도 역할과 해결한 문제를 "
                   "구체적으로 적어 두면 공고 역량과 연결할 수 있어요.")

    # 경험별 관련성 막대그래프
    names = [exp_by_id[x.experience_id].title for x in m.experiences]
    fig = go.Figure(go.Bar(x=[x.score for x in m.experiences], y=names, orientation="h",
                           marker_color=[REL_COLOR[x.relevance_type] for x in m.experiences],
                           text=[f"{x.score:.0f}" for x in m.experiences], textposition="outside"))
    fig.update_layout(height=60 + 42 * len(names), margin=dict(l=10, r=30, t=30, b=10),
                      title="전체 경험별 직무 관련성 (참고 지표)", xaxis=dict(range=[0, 105]),
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    st.markdown(" ".join(rel_badge(r) for r in REL_COLOR)
                + f" <span class='meta'>직접 관련 = 점수 40 이상 · 간접 활용 = 공고와 연결할 역량이 있는 경험</span>",
                unsafe_allow_html=True)

    for em in m.experiences:
        e = exp_by_id[em.experience_id]
        with st.expander(f"{em.rank}. {e.title} — {em.score:.0f}점 · {em.relevance_type}"):
            st.write("**추천 이유:** " + (em.recommendation_reason or "-"))
            if em.matches:
                st.dataframe(pd.DataFrame([{
                    "요구 역량": f"{x.requirement_id} {rm[x.requirement_id].name}", "관련 수준": x.level,
                    "경험 근거(인용)": x.evidence, "근거 확인": "✔" if x.verified else "⚠ 기록에서 미확인"}
                    for x in em.matches if x.requirement_id in rm]), hide_index=True, width="stretch")
            if em.emphasis_points:
                st.markdown("**자기소개서·면접에서 강조할 내용**")
                for pt in em.emphasis_points:
                    st.markdown(f"- {pt}")
            if em.transferable:
                st.markdown("**이 공고에서 함께 살릴 수 있는 역량**")
                for t in em.transferable:
                    st.markdown(f"- **{t.competency}** → {t.target}  \n  근거: _{t.evidence}_  \n  💬 {t.how_to_use}")
    show_warnings(m.warnings)


def render_gap(g: GapAnalysis, p: PostingAnalysis, experiences: list[Experience]) -> None:
    rm = p.req_map()
    titles = {e.id: e.title for e in experiences}
    big, sub = _gap_headline(g, rm)
    todo = sorted([a for a in g.assessments if a.status != "확인됨"], key=lambda a: -a.priority)
    first = f"<div class='sub'>가장 먼저 할 일: <b>{escape(rm[todo[0].requirement_id].name)}</b> — {escape(todo[0].action)}</div>" if todo else ""
    st.markdown(f"<div class='headline'><div class='big'>{escape(big)}</div><div class='sub'>{escape(sub)}</div>{first}</div>",
                unsafe_allow_html=True)

    # 세 묶음: 강점 / 구체화 필요 / 근거 없음
    def item(a):
        r = rm[a.requirement_id]
        src = ", ".join(titles.get(i, "") for i in a.related_experience_ids) or (
            "직접 입력한 보유 역량" if "직접입력" in a.evidence_source else "")
        tag = " <small>(필수)</small>" if r.category == "필수" else ""
        return f"<li>{escape(r.name)}{tag}" + (f"<br><small>근거: {escape(src)}</small>" if src else "") + "</li>"

    buckets = [("확인됨", "바로 어필할 강점", "면접·자기소개서에서 근거 경험과 함께 내세우세요"),
               ("추가확인필요", "구체화가 필요한 역량", "관련 경험은 있지만 수행 수준이 드러나지 않아요"),
               ("미확인", "아직 근거가 없는 역량", "역량이 없다는 뜻이 아니라 등록된 기록에서 찾지 못했다는 뜻이에요")]
    cols = st.columns(3)
    for col, (status, title, hint) in zip(cols, buckets):
        items = sorted([a for a in g.assessments if a.status == status],
                       key=lambda a: (rm[a.requirement_id].category != "필수", -a.priority))
        body = "<ul>" + "".join(item(a) for a in items) + "</ul>" if items else "<div class='hint'>해당 없음</div>"
        col.markdown(f"<div class='bucket' style='border-top:4px solid {STATUS_COLOR[status]}'>"
                     f"<h4>{title} · {len(items)}개</h4><div class='hint'>{hint}</div>{body}</div>",
                     unsafe_allow_html=True)

    if todo:
        st.markdown("#### 지금 할 일 (우선순위 순)")
        for i, a in enumerate(todo[:3], 1):
            r = rm[a.requirement_id]
            st.markdown(f"<div class='todo'><div class='n'>{i}</div><div><b>{escape(r.name)}"
                        f"{' · 필수' if r.category == '필수' else ''}</b><span>{escape(a.action)}</span></div></div>",
                        unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if g.learning_directions:
            st.markdown("#### 추천 학습 방향")
            for d in g.learning_directions:
                st.markdown(f"- **{d.competency}** — {d.direction}" + (f" *({d.resource_type})*" if d.resource_type else ""))
    with c2:
        if g.project_suggestions:
            st.markdown("#### 역량을 증명할 활동 제안")
            for s_ in g.project_suggestions:
                st.markdown(f"- **{s_.title}** — {s_.description}")
    if g.summary:
        st.caption("AI 종합 의견: " + g.summary)

    with st.expander("상세 근거와 그래프 보기"):
        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            for s_, color in STATUS_COLOR.items():
                fig.add_bar(name=STATUS_LABEL[s_], marker_color=color, x=["필수 역량", "우대 역량"],
                            y=[sum(1 for a in g.assessments if a.status == s_ and rm[a.requirement_id].category == c)
                               for c in ("필수", "우대")])
            fig.update_layout(barmode="stack", height=300, title="요구 역량 판정 분포",
                              margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")
        with right:
            if todo:
                fig = go.Figure(go.Bar(x=[a.priority for a in todo], y=[rm[a.requirement_id].name[:22] for a in todo],
                                       orientation="h", marker_color=[STATUS_COLOR[a.status] for a in todo]))
                fig.update_layout(height=300, title="보완 우선순위 (5 = 가장 시급)", xaxis=dict(range=[0, 5.5], dtick=1),
                                  yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.DataFrame([{
            "역량": f"{a.requirement_id} {rm[a.requirement_id].name}", "구분": rm[a.requirement_id].category,
            "판정": STATUS_LABEL[a.status], "근거 출처": a.evidence_source, "판단 근거": a.evidence,
            "근거 경험": ", ".join(titles.get(i, str(i)) for i in a.related_experience_ids) or "-",
            "우선순위": a.priority, "실천 방안": a.action} for a in g.assessments]),
            hide_index=True, width="stretch")
    show_warnings(g.warnings)


_BLANK = re.compile(r"\[([^\]]+)\]")


def _answer_html(text: str) -> str:
    """예상 답변을 표시. [대괄호] 빈칸은 노란색으로 강조."""
    return _BLANK.sub(lambda m: f"<mark>[{m.group(1)}]</mark>", escape(text))


def render_interview(iv: InterviewSet, p: PostingAnalysis, experiences: list[Experience]) -> None:
    titles = {e.id: e.title for e in experiences}
    rm = p.req_map()
    st.info("예상 답변은 내 경험 기록만으로 만든 초안입니다. 노란색 [빈칸]은 기록에 없는 정보이니 실제 내용으로 채우고, "
            "그대로 외우기보다 단계별 핵심만 기억해 자기 말로 연습하세요.")
    types = sorted({q.qtype for q in iv.questions})
    chosen = st.multiselect("질문 유형 필터", types, default=types)
    for i, q in enumerate(iv.questions, 1):
        if q.qtype not in chosen:
            continue
        with st.container(border=True):
            st.markdown(f"**Q{i}. {q.question}**")
            st.markdown(tags([q.qtype], "req") + tags(titles.get(x, "") for x in q.related_experience_ids)
                        + tags((rm[x].name for x in q.related_requirement_ids if x in rm), "pref"),
                        unsafe_allow_html=True)
            if q.answer_guide:
                st.markdown(f"<div class='strategy'>💡 <b>답변 전략</b> — {escape(q.answer_guide)}</div>",
                            unsafe_allow_html=True)
            with st.expander("예상 답변과 답변 구성 보기", expanded=(i == 1)):
                if q.answer_steps:
                    st.markdown("<div class='stepline'>" + "".join(
                        f"<div class='k'>{escape(s_.step)}</div><div>{_answer_html(s_.content)}</div>"
                        for s_ in q.answer_steps) + "</div>", unsafe_allow_html=True)
                if q.sample_answer:
                    st.markdown("**예상 답변**")
                    st.markdown(f"<div class='answer'>{_answer_html(q.sample_answer)}</div>", unsafe_allow_html=True)
                    st.caption(f"약 {len(q.sample_answer)}자 · 말하기 약 {max(1, round(len(q.sample_answer) / 300))}분")
                if q.unverified_numbers:
                    st.error(f"기록에 없는 수치가 포함되어 있습니다: {', '.join(q.unverified_numbers)} — 실제 값으로 고치거나 빼세요.")
                c1, c2 = st.columns(2)
                with c1:
                    if q.follow_ups:
                        st.markdown("**예상 꼬리 질문**")
                        for f_ in q.follow_ups:
                            st.markdown(f"- {f_}")
                with c2:
                    other = [c for c in q.cautions if not c.startswith("예상 답변의 수치")]
                    if other:
                        st.markdown("**주의할 점**")
                        for c in other:
                            st.markdown(f"- {c}")
                st.caption(f"질문 의도: {q.intent}" + (f" · 핵심 키워드: {', '.join(q.keywords)}" if q.keywords else ""))
    if iv.general_tips:
        st.markdown("**면접 준비 팁**")
        for t in iv.general_tips:
            st.markdown(f"- {t}")
    show_warnings(iv.warnings)


# ---------------------------------------------------------------------------
# 서류 가산점
# ---------------------------------------------------------------------------
def render_screening_summary(report, show_improvements: bool = True) -> None:
    from grounding import fmt_points
    from screening import headline
    big, sub = headline(report)
    pct = (report.total / report.max_total) if report.max_total else 0
    st.markdown(f"<div class='headline'><div class='big'>{escape(big)}</div><div class='sub'>{escape(sub)}</div>"
                f"<div class='bar'><div style='width:{pct * 100:.0f}%'></div></div></div>", unsafe_allow_html=True)
    cols = st.columns(len(report.categories) or 1)
    for col, c in zip(cols, report.categories):
        left = c.max_possible - c.got
        col.markdown(f"<div class='bucket'><div class='hint'>{escape(c.category)}</div>"
                     f"<div class='score'>{fmt_points(c.got)}<span class='meta'> / {fmt_points(c.max_possible)}점</span></div>"
                     f"<div class='meta'>{'만점' if left <= 0 else f'{fmt_points(left)}점 더 받을 수 있음'}</div></div>",
                     unsafe_allow_html=True)
    if show_improvements:
        render_improvements(report)


def render_improvements(report) -> None:
    from grounding import fmt_points
    if report.improvements:
        st.markdown("#### 보완하면 오르는 점수")
        st.caption("현재 보유 항목과 '같은 분야 최고 1개만 인정', '분야별 최대 점수' 규칙을 반영한 실제 상승 점수입니다.")
        for i, (r, gain) in enumerate(report.improvements[:5], 1):
            st.markdown(f"<div class='todo'><div class='n'>{i}</div><div><b>{escape(r.item)} · +{fmt_points(gain)}점</b>"
                        f"<span>{escape(r.category)} 항목 (공고 배점 {fmt_points(r.points)}점)</span></div></div>",
                        unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 면접 방식별 준비
# ---------------------------------------------------------------------------
def _tips(iv, fmt: str) -> None:
    tips = next((t.tips for t in iv.format_tips if t.format == fmt), [])
    if tips:
        st.markdown("<div class='strategy'>💡 <b>준비 요령</b><br>" + "<br>".join(f"· {escape(t)}" for t in tips) + "</div>",
                    unsafe_allow_html=True)


def _steps_html(steps) -> str:
    return "<div class='stepline'>" + "".join(
        f"<div class='k'>{escape(s_.step)}</div><div>{_answer_html(s_.content)}</div>" for s_ in steps) + "</div>"


def render_pt(iv) -> None:
    _tips(iv, "PT 면접")
    for i, t in enumerate(iv.pt_topics, 1):
        with st.container(border=True):
            st.markdown(f"**과제 {i}. {t.title}**")
            if t.basis:
                st.markdown(tags([t.basis], "pref"), unsafe_allow_html=True)
            if t.background:
                st.write(t.background)
            with st.expander("발표 구성과 예상 질문 보기", expanded=(i == 1)):
                if t.structure:
                    st.markdown("**발표 구성**")
                    st.markdown(_steps_html(t.structure), unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                with c1:
                    if t.key_points:
                        st.markdown("**근거로 쓸 내 경험**")
                        for k in t.key_points:
                            st.markdown(f"- {k}")
                with c2:
                    if t.expected_questions:
                        st.markdown("**발표 후 예상 질문**")
                        for q in t.expected_questions:
                            st.markdown(f"- {q}")
                if t.time_plan:
                    st.caption("시간 배분 — " + t.time_plan)


def render_discussion(iv) -> None:
    _tips(iv, "토론 면접")
    for i, t in enumerate(iv.discussion_topics, 1):
        with st.container(border=True):
            st.markdown(f"**주제 {i}. {t.title}**")
            st.markdown(tags([t.kind], "req"), unsafe_allow_html=True)
            a, b = ("찬성 논거", "반대 논거") if t.kind == "찬반형" else ("방안 A", "방안 B")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**{a}**")
                for x in t.pro_points:
                    st.markdown(f"- {x}")
            with c2:
                st.markdown(f"**{b}**")
                for x in t.con_points:
                    st.markdown(f"- {x}")
            if t.strategy:
                st.markdown(f"<div class='answer'>🎯 <b>나의 전략</b> — {escape(t.strategy)}</div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                if t.good_behaviors:
                    st.markdown("**좋게 평가받는 행동**")
                    for x in t.good_behaviors:
                        st.markdown(f"- {x}")
            with c2:
                if t.avoid:
                    st.markdown("**피해야 할 행동**")
                    for x in t.avoid:
                        st.markdown(f"- {x}")


def render_situation(iv) -> None:
    _tips(iv, "상황 면접")
    for i, c in enumerate(iv.situation_cases, 1):
        with st.container(border=True):
            st.markdown(f"**상황 {i}. {c.situation}**")
            if c.evaluates:
                st.caption("평가 요소: " + c.evaluates)
            with st.expander("답변 구성과 예상 답변 보기", expanded=(i == 1)):
                if c.answer_steps:
                    st.markdown(_steps_html(c.answer_steps), unsafe_allow_html=True)
                if c.sample_answer:
                    st.markdown(f"<div class='answer'>{_answer_html(c.sample_answer)}</div>", unsafe_allow_html=True)
                if c.unverified_numbers:
                    st.error(f"기록에 없는 수치: {', '.join(c.unverified_numbers)} — 실제 값으로 고치거나 빼세요.")


def render_interview_formats(iv, p, experiences) -> None:
    formats = iv.formats_used or ["개별 면접"]
    tabs = st.tabs(formats)
    for tab, fmt in zip(tabs, formats):
        with tab:
            if fmt == "개별 면접":
                _tips(iv, fmt)
                render_interview(iv, p, experiences)
            elif fmt == "PT 면접":
                render_pt(iv)
            elif fmt == "토론 면접":
                render_discussion(iv)
            elif fmt == "상황 면접":
                render_situation(iv)
    if "개별 면접" not in formats:
        show_warnings(iv.warnings)


TARGET_COLOR = {"안정권": "#2F855A", "합격선 근접": "#C68A12", "합격선 미달": "#9B2C2C"}


def render_target(t, max_total: float) -> None:
    from grounding import fmt_points
    top = max(max_total, t.target, t.total) or 1
    pos = lambda v: f"{min(v / top, 1) * 100:.1f}%"
    color = TARGET_COLOR[t.status]
    st.markdown(f"""<div class="gauge">
<div class="track"></div><div class="fill" style="width:{pos(t.total)};background:{color}"></div>
<div class="mark" style="left:{pos(t.cutoff)}"><span>합격선 {fmt_points(t.cutoff)}점</span></div>
<div class="mark stable" style="left:{pos(t.target)}"><span>안정권 {fmt_points(t.target)}점</span></div>
<div class="me" style="left:{pos(t.total)};background:{color}" title="내 점수"></div></div>""", unsafe_allow_html=True)
    if t.status == "안정권":
        msg = f"✅ 안정권입니다. 합격선보다 {fmt_points(t.total - t.cutoff)}점 높아요."
    elif t.status == "합격선 근접":
        msg = f"⚠️ 합격선은 넘었지만 안정권까지 {fmt_points(t.need_target)}점이 더 필요해요."
    else:
        msg = f"❗ 합격선까지 {fmt_points(t.need_cutoff)}점, 안정권까지 {fmt_points(t.need_target)}점이 더 필요해요."
    st.markdown(f"<div class='status-line' style='color:{color}'>{msg}</div>", unsafe_allow_html=True)
    if t.paths:
        goal = "안정권" if t.reachable else "합격선"
        st.markdown(f"**{goal}에 도달하는 가장 짧은 방법**")
        for i, (rules, score) in enumerate(t.paths, 1):
            names = " + ".join(r.item for r in rules)
            st.markdown(f"<div class='todo'><div class='n'>{i}</div><div><b>{escape(names)}</b>"
                        f"<span>취득 시 {fmt_points(score)}점 ({len(rules)}개 항목)</span></div></div>", unsafe_allow_html=True)
    if not t.reachable and t.status != "안정권":
        st.caption("공고의 모든 자격증·어학 항목을 갖춰도 안정권 점수에 닿지 않아요(우대 항목 제외). "
                   "필기·면접 등 다른 전형에서 차이를 만드는 전략이 필요합니다.")


# ---------------------------------------------------------------------------
# 기업 리서치
# ---------------------------------------------------------------------------
NEWS_KIND_LABEL = {"기업": "기업 뉴스", "업계": "업계 뉴스", "사회": "사회 이슈"}


def _news_line(n) -> str:
    title = escape(n.title)
    link = f"<a href='{escape(n.link)}' target='_blank'>{title}</a>" if n.link else title
    return f"<li>{link} <span class='meta'>· {escape(n.source)} {escape(n.published)}</span></li>"


def render_news_list(news) -> None:
    for kind in ("기업", "업계", "사회"):
        items = [n for n in news if n.kind == kind]
        if items:
            st.markdown(f"**{NEWS_KIND_LABEL[kind]}**")
            st.markdown("<ul>" + "".join(_news_line(n) for n in items) + "</ul>", unsafe_allow_html=True)


def _issue_card(it, news_by_id) -> None:
    with st.container(border=True):
        st.markdown(f"**{it.title}**")
        if it.summary:
            st.write(it.summary)
        if it.why_it_matters:
            st.markdown(f"<div class='strategy'>🔗 <b>지원 기업과의 관련성</b> — {escape(it.why_it_matters)}</div>",
                        unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if it.talking_points:
                st.markdown("**면접에서 말할 포인트**")
                for x in it.talking_points:
                    st.markdown(f"- {x}")
        with c2:
            if it.expected_questions:
                st.markdown("**예상 질문**")
                for x in it.expected_questions:
                    st.markdown(f"- {x}")
        srcs = [news_by_id[i] for i in it.news_ids if i in news_by_id]
        if srcs:
            st.markdown("<span class='meta'>근거 뉴스</span><ul>" + "".join(_news_line(n) for n in srcs) + "</ul>",
                        unsafe_allow_html=True)


def render_research(r, news, experiences) -> None:
    titles = {e.id: e.title for e in experiences}
    news_by_id = {n.id: n for n in news}
    t1, t2, t3, t4 = st.tabs(["인재상 가이드", "기업·업계 이슈", "사회 이슈", "뉴스 목록"])
    with t1:
        if not r.value_guides:
            st.info("인재상이 없어 가이드를 만들지 않았어요. 위에서 인재상을 입력해 주세요.")
        st.caption(f"인재상 출처: {r.value_source}. 자기소개서 문항과 면접 답변을 이 인재상에 맞춰 구성해 보세요.")
        for g in r.value_guides:
            exp = ", ".join(titles.get(i, "") for i in g.experience_ids)
            st.markdown(
                f"<div class='tf' style='border-left-color:#1E3A5F'><h4>{escape(g.value)}</h4>"
                + (f"<div class='use'>{escape(g.meaning)}</div>" if g.meaning else "")
                + (f"<div class='row'><span class='comp'>연결할 경험</span> <span class='arrow'>{escape(exp)}</span>"
                   f"<div class='quote' style='margin-top:.25rem'>{escape(g.evidence)}</div></div>" if exp else
                   "<div class='row meta'>아직 연결할 경험이 없어요. 관련 경험을 경험 라이브러리에 기록해 보세요.</div>")
                + (f"<div class='row'><span class='comp'>자기소개서 예시</span><div class='answer' style='margin-top:.3rem'>"
                   f"{_answer_html(g.resume_sentence)}</div></div>" if g.resume_sentence else "")
                + (f"<div class='use'>💬 {escape(g.interview_tip)}</div>" if g.interview_tip else "")
                + "</div>", unsafe_allow_html=True)
    with t2:
        items = [i for i in r.issues if i.kind in ("기업", "업계")]
        if not items:
            st.info("기업·업계 뉴스가 없어요. 업계 검색어를 바꿔 다시 불러와 보세요.")
        for it in items:
            _issue_card(it, news_by_id)
    with t3:
        items = [i for i in r.issues if i.kind == "사회"]
        if not items:
            st.info("사회 이슈 뉴스가 없어요. '최신 뉴스 불러오기'를 다시 눌러 보세요.")
        else:
            st.caption("요약은 뉴스 제목을 바탕으로 만든 것이라 세부 내용이 다를 수 있어요. 면접 전에 기사 원문으로 꼭 확인하세요.")
        for it in items:
            _issue_card(it, news_by_id)
    with t4:
        render_news_list(news)
    show_warnings(r.warnings)
