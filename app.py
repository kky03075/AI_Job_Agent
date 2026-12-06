"""AI 취업 준비 Agent — Streamlit 메인 애플리케이션.

실행: streamlit run app.py
화면 구성(사이드바 이동)
  1. 홈 · 취업 목표   2. 채용공고 분석   3. 나의 경험 라이브러리
  4. AI 분석 결과     5. 면접 준비
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

import ui_components as ui
from config import (ANALYSIS_PURPOSES, APPLY_TYPES, BASE_DIR, EXPERIENCE_TYPES, JOB_SUGGESTIONS,
                    STAGE_LABELS, load_settings)
from doc_loader import ExtractionError, extract_pdf_text, extract_url_text
from llm_client import LLMError, build_client
from pipeline import AnalysisContext, run_pipeline, stage_hashes, validate_inputs
from grounding import fmt_points
from report import to_json, to_markdown
from screening import auto_held, compute, target_analysis
import agents
import news as news_mod
from pipeline import _h
from schemas import INTERVIEW_FORMATS, Experience, PostingInput, Profile, ResearchBrief, Skills
from storage import Storage

st.set_page_config(page_title="AI 취업 준비 Agent", page_icon="🧭", layout="wide")
ui.inject_css()

PAGES = ["홈 · 취업 목표", "채용공고 분석", "나의 경험 라이브러리", "AI 분석 결과", "기업 리서치", "면접 준비"]
PROFILE_KEYS = list(Profile.model_fields)
SKILL_KEYS = list(Skills.model_fields)
POSTING_KEYS = list(PostingInput.model_fields)
SKILL_LABELS = {"tools": "보유 기술 및 활용 도구", "languages": "프로그래밍 언어", "certificates": "자격증",
                "education_courses": "교육 이수 내용", "foreign_languages": "외국어 역량", "others": "기타 직무 관련 역량",
                "preferential": "우대 대상 (해당 시)"}
SKILL_HELP = {
    "certificates": "자격증 이름을 정확히 적으면 공기업 가산점이 자동 계산됩니다. 예: 전기기사, 한국사능력검정시험 1급",
    "foreign_languages": "시험명과 점수를 함께 적으세요. 예: TOEIC 820, OPIc IH, TOEIC Speaking 150",
    "preferential": "예: 지역인재, 취업지원대상자. 이 항목은 외부 AI로 보내지 않고 가산점 계산에만 씁니다.",
}
SAMPLES = {
    "private": ("사기업 샘플 (백엔드 개발)", "sample_experiences.json", "sample_posting.txt", "한빛데이터", "백엔드 개발자"),
    "public": ("공기업 샘플 (전기 직무)", "public_experiences.json", "public_posting.txt", "한빛전력공사", "전기 분야 신입"),
}


# ---------------------------------------------------------------------------
# 초기화: 설정, 저장소, 세션 상태
# ---------------------------------------------------------------------------
@st.cache_resource
def get_storage(path: str) -> Storage:
    return Storage(path)


settings = load_settings()
store = get_storage(str(settings.db_path))
ss = st.session_state


PERSIST_KEYS = ([f"pf_{k}" for k in PROFILE_KEYS] + [f"sk_{k}" for k in SKILL_KEYS]
                + [f"po_{k}" for k in POSTING_KEYS] + ["n_questions", "purpose", "demo_mode", "interview_formats",
                                                       "values_text", "industry_query", "cut_value", "cut_margin"])


def init_state() -> None:
    if ss.get("_init"):
        # Streamlit은 화면에 그려지지 않은 위젯의 값을 지우므로, 매 실행마다 값을 다시 고정한다.
        # (화면을 이동해도 입력값이 유지되도록 하는 처리)
        for k in PERSIST_KEYS:
            if k in ss:
                ss[k] = ss[k]
        return
    profile, skills, posting = store.load_profile(), store.load_skills(), store.load_current_posting()
    for k in PROFILE_KEYS:
        ss[f"pf_{k}"] = getattr(profile, k)
    for k in SKILL_KEYS:
        ss[f"sk_{k}"] = getattr(skills, k)
    for k in POSTING_KEYS:
        ss[f"po_{k}"] = getattr(posting, k)
    ss.update(page=PAGES[0], results={}, result_hashes={}, n_questions=9, editing_id=None,
              pending_delete=None, purpose="전체 취업 준비 분석", extracted_text="", demo_mode=False,
              interview_formats=[], _init=True)
    restore_cached_results()


def current_profile() -> Profile:
    return Profile(**{k: ss[f"pf_{k}"] for k in PROFILE_KEYS})


def current_skills() -> Skills:
    return Skills(**{k: ss[f"sk_{k}"] for k in SKILL_KEYS})


def current_posting() -> PostingInput:
    return PostingInput(**{k: ss[f"po_{k}"] for k in POSTING_KEYS})


def current_context() -> AnalysisContext:
    return AnalysisContext(profile=current_profile(), posting=current_posting(),
                           experiences=store.list_experiences(), skills=current_skills(),
                           n_questions=ss.n_questions, interview_formats=list(ss.get("interview_formats", [])),
                           issues=research_issues())


def research_issues() -> list[dict]:
    """기업 리서치 결과가 현재 기업 것이면, 면접 준비에 쓸 이슈 요약을 돌려준다."""
    r = ss.get("research")
    if not r or ss.get("research_company") != _research_company():
        return []
    return [{"title": i.title, "kind": i.kind, "summary": i.summary, "why": i.why_it_matters} for i in r.issues[:6]]


def use_mock() -> bool:
    return (not settings.has_api_key) or ss.get("demo_mode", False)


def model_name() -> str:
    return "mock" if use_mock() else settings.model


def restore_cached_results() -> None:
    """앱을 다시 실행했을 때, 입력이 같다면 저장된 분석 결과를 다시 불러온다."""
    from pipeline import STAGE_MODELS
    hashes = stage_hashes(current_context(), model_name())
    for stage, h in hashes.items():
        cached = store.cache_get(h)
        if cached is None:
            break
        ss.results[stage] = STAGE_MODELS[stage].model_validate(cached)
        ss.result_hashes[stage] = h


def go(page: str) -> None:
    ss.page = page


init_state()


# ---------------------------------------------------------------------------
# 분석 실행 (모든 화면의 '분석 시작' 버튼이 이 함수를 사용)
# ---------------------------------------------------------------------------
def run_analysis(purpose: str, force: bool = False) -> bool:
    ctx = current_context()
    store.save_profile(ctx.profile)
    store.save_skills(ctx.skills)
    store.save_current_posting(ctx.posting)
    problems = validate_inputs(ctx, purpose)
    if problems:
        for p in problems:
            st.warning(p)
        return False
    try:
        client = build_client(settings, use_mock=use_mock())
    except LLMError as e:
        st.error(str(e))
        return False

    states = {s: "pending" for s in STAGE_LABELS}
    tracker = st.empty()
    tracker.markdown(ui.step_tracker(states), unsafe_allow_html=True)

    with st.status("AI Agent 분석을 시작합니다...", expanded=True) as status:
        def on_progress(stage: str, state: str, msg: str) -> None:
            if stage in states:
                states[stage] = state
                tracker.markdown(ui.step_tracker(states), unsafe_allow_html=True)
            status.update(label=msg)
            st.write(("✔ " if state in ("done", "cached") else "… " if state == "running" else "✕ ") + msg)

        result = run_pipeline(purpose, ctx, client, model_name=model_name(), cache_get=store.cache_get,
                              cache_put=store.cache_put, on_progress=on_progress, force=force)
        if result.errors:
            status.update(label="분석이 중단되었습니다", state="error")
        else:
            status.update(label="분석 완료", state="complete", expanded=False)

    # 새 결과 반영. 앞 단계가 다시 계산되었으면 그 이후의 오래된 결과는 버린다.
    for stage in STAGE_LABELS:
        if stage in result.results:
            ss.results[stage] = result.results[stage]
            ss.result_hashes[stage] = result.hashes[stage]
        elif result.hashes and ss.result_hashes.get(stage) != result.hashes.get(stage):
            ss.results.pop(stage, None)
            ss.result_hashes.pop(stage, None)
    for e in result.errors:
        st.error(e)
    if not result.errors:
        store.save_posting_history(ctx.posting)
    return not result.errors


def stale_notice() -> None:
    """입력이 바뀌어 결과가 현재 입력과 맞지 않으면 알려 준다."""
    if not ss.results:
        return
    now = stage_hashes(current_context(), model_name())
    changed = [STAGE_LABELS[s] for s in ss.results if ss.result_hashes.get(s) != now[s]]
    if changed:
        st.info(f"입력(공고·경험·역량·질문 수)이 바뀌어 다음 결과가 최신이 아닙니다: {', '.join(changed)}. "
                "다시 분석하면 바뀐 단계부터 새로 실행됩니다.")


# ---------------------------------------------------------------------------
# 사이드바
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧭 AI 취업 준비 Agent")
    st.radio("화면 이동", PAGES, key="page", label_visibility="collapsed")


def render_sidebar_status() -> None:
    """페이지 실행(분석 포함) 이후에 그려서 최신 상태를 보여 준다."""
    with st.sidebar:
        st.divider()
        if settings.has_api_key:
            st.toggle("데모 모드 (AI 호출 없이 규칙 기반 응답)", key="demo_mode")
            st.caption(f"AI 모델: `{settings.model}`" + (" · 데모 모드 사용 중" if ss.get("demo_mode") else ""))
        else:
            st.warning("API 키가 없어 **데모 모드**로 동작합니다. 실제 AI 분석은 `.env`에 OPENAI_API_KEY를 설정한 뒤 다시 실행하세요.")
        pf = current_profile()
        exps_count = len(store.list_experiences())
        st.markdown(f"**목표 직무** {pf.desired_job or '미설정'}  \n**지원 기업** {ss.po_company or pf.target_company or '미설정'}  \n"
                    f"**등록 경험** {exps_count}개")
        done = [STAGE_LABELS[s] for s in STAGE_LABELS if s in ss.results]
        st.caption("완료된 분석: " + (", ".join(done) if done else "없음"))
        with st.expander("🔒 외부 AI로 전송되는 정보"):
            st.markdown("분석 시 아래 정보만 AI API로 전송됩니다.\n"
                        "- 채용공고 내용, 기업명·직무\n- 희망 직무·산업·지원 유형·전공/학력\n"
                        "- 경험 라이브러리 내용, 직접 입력한 보유 역량\n\n"
                        "이름·연락처 등 개인 식별 정보는 입력받지 않습니다. 경험 내용에 개인정보(실명, 학번 등)를 쓰지 마세요. "
                        "데모 모드에서는 외부로 아무것도 전송하지 않습니다.")
        if st.button("분석 캐시 비우기", help="저장된 단계별 분석 결과를 지우고 다음 분석 때 AI를 다시 호출합니다."):
            store.cache_clear()
            st.toast("분석 캐시를 비웠습니다.")




# ---------------------------------------------------------------------------
# 1. 홈 · 취업 목표
# ---------------------------------------------------------------------------
def load_sample(kind: str) -> None:
    """샘플을 불러온다. 다른 샘플의 경험은 지우고, 사용자가 직접 등록한 경험은 그대로 둔다."""
    _, exp_file, posting_file, company, job = SAMPLES[kind]
    data = json.loads((BASE_DIR / "sample_data" / exp_file).read_text(encoding="utf-8"))
    for k, v in data["profile"].items():
        ss[f"pf_{k}"] = v
    for k in SKILL_KEYS:
        ss[f"sk_{k}"] = data["skills"].get(k, "")
    other_titles = set()
    for other, (_, f, *_rest) in SAMPLES.items():
        if other != kind:
            other_titles |= {e["title"] for e in json.loads((BASE_DIR / "sample_data" / f).read_text(encoding="utf-8"))["experiences"]}
    existing = store.list_experiences()
    for e in existing:
        if e.title in other_titles:
            store.delete_experience(e.id)
    have = {e.title for e in store.list_experiences()}
    for e in data["experiences"]:
        if e["title"] not in have:
            store.add_experience(Experience(**e))
    ss.po_company, ss.po_job_title = company, job
    ss.po_body = (BASE_DIR / "sample_data" / posting_file).read_text(encoding="utf-8")
    for k in ("tasks", "qualifications", "preferences"):
        ss[f"po_{k}"] = ""
    ss.interview_formats = []
    store.save_profile(current_profile()); store.save_skills(current_skills()); store.save_current_posting(current_posting())


def pick_job_suggestion() -> None:
    if ss.job_pick and ss.job_pick != "직접 입력":
        ss.pf_desired_job = ss.job_pick


def page_home() -> None:
    st.title("AI 취업 준비 Agent")
    st.markdown("채용공고와 나의 경험을 입력하면 네 개의 AI Agent가 차례로 **공고 분석 → 경험 매칭 → 역량 비교 → 면접 질문**을 수행합니다. "
                "한 번 등록한 경험은 저장되어 다른 공고에도 그대로 다시 쓸 수 있습니다.")
    cols = st.columns(4)
    feats = [("채용공고 분석", "필수·우대 역량을 공고 원문 근거와 함께 정리"),
             ("경험 매칭", "요구 역량과 관련성이 높은 경험 TOP 3 추천"),
             ("역량 비교", "보유 근거 확인 / 추가 확인 필요 / 미확인으로 구분"),
             ("면접 질문", "내 경험과 공고를 연결한 맞춤 질문과 답변 가이드")]
    for i, (c, (t, d)) in enumerate(zip(cols, feats), 1):
        c.markdown(f'<div class="card"><div class="meta">STEP {i + 1}</div><h4>{t}</h4>'
                   f'<div style="font-size:.88rem">{d}</div></div>', unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("취업 목표 설정")
        st.selectbox("직무 예시에서 고르기 (선택)", ["직접 입력"] + JOB_SUGGESTIONS, key="job_pick",
                     on_change=pick_job_suggestion)
        with st.form("profile_form"):
            st.text_input("희망 직무 *", key="pf_desired_job", placeholder="예: 백엔드 개발, 회로 설계, 브랜드 마케팅")
            c1, c2 = st.columns(2)
            c1.text_input("희망 산업 분야", key="pf_industry", placeholder="예: 반도체, 핀테크, 유통")
            c2.text_input("지원 기업명", key="pf_target_company", placeholder="정해지지 않았다면 비워 두세요")
            c1.selectbox("지원 유형", APPLY_TYPES, key="pf_apply_type")
            c2.text_input("전공 및 학력", key="pf_education", placeholder="예: 전자공학과 4학년")
            st.text_area("취업 준비 목적", key="pf_goal", height=70, placeholder="예: 첫 공채 지원 전에 경험 정리")
            if st.form_submit_button("목표 저장", type="primary"):
                if not ss.pf_desired_job.strip():
                    st.warning("희망 직무를 입력해 주세요.")
                else:
                    store.save_profile(current_profile())
                    st.success("취업 목표를 저장했습니다.")
    with right:
        st.subheader("분석 시작")
        exps = store.list_experiences()
        posting_ok = len(current_posting().combined_text()) >= 30
        st.markdown(f"- 채용공고: {'✅ 입력됨' if posting_ok else '⬜ 미입력'}\n"
                    f"- 등록 경험: {'✅' if exps else '⬜'} {len(exps)}개\n"
                    f"- 보유 역량: {'✅ 입력됨' if not current_skills().is_empty() else '⬜ 선택 사항'}")
        st.radio("분석 목적", list(ANALYSIS_PURPOSES), key="purpose")
        if st.button("분석 시작", type="primary", width="stretch"):
            if run_analysis(ss.purpose):
                st.success("분석이 끝났습니다. 'AI 분석 결과' 또는 '면접 준비' 화면에서 확인하세요.")
        c1, c2 = st.columns(2)
        c1.button("공고 입력하기", on_click=go, args=("채용공고 분석",), width="stretch")
        c2.button("경험 등록하기", on_click=go, args=("나의 경험 라이브러리",), width="stretch")
        st.markdown("**샘플 데이터로 체험하기**")
        s1, s2 = st.columns(2)
        s1.button("사기업 샘플", on_click=load_sample, args=("private",), width="stretch",
                  help="가상의 백엔드 개발자 공고와 경험 4개를 불러옵니다. 직접 등록한 경험은 지워지지 않습니다.")
        s2.button("공기업 샘플", on_click=load_sample, args=("public",), width="stretch",
                  help="가상의 공기업 전기직 공고(서류 가산점표, PT·토론 면접 포함)와 경험 4개를 불러옵니다.")

    st.subheader(f"저장된 경험 ({len(exps)}개)")
    if not exps:
        st.info("아직 등록된 경험이 없습니다. '나의 경험 라이브러리'에서 프로젝트·활동을 추가해 보세요.")
    for e in exps[:6]:
        st.markdown(f'<div class="card"><div class="meta">{e.exp_type} · {e.period or "기간 미입력"}</div>'
                    f'<h4>{ui.escape(e.title)}</h4>{ui.tags(e.skill_tags)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. 채용공고 분석
# ---------------------------------------------------------------------------
def use_extracted() -> None:
    ss.po_body = ss.extracted_text
    ss.extracted_text = ""


def load_history() -> None:
    sel = ss.get("history_pick")
    for pid, label, posting in store.list_posting_history():
        if label == sel:
            for k in POSTING_KEYS:
                ss[f"po_{k}"] = getattr(posting, k)


def clear_posting() -> None:
    for k in POSTING_KEYS:
        ss[f"po_{k}"] = ""


def page_posting() -> None:
    st.title("채용공고 분석")
    st.caption("공고 전체를 붙여넣으면 AI가 담당 업무·필수 자격·우대사항을 구분합니다. 등록된 경험은 그대로 유지됩니다.")
    history = store.list_posting_history()
    if history:
        c1, c2, c3 = st.columns([4, 1, 1])
        c1.selectbox("이전에 분석한 공고 불러오기", [h[1] for h in history], key="history_pick")
        c2.button("불러오기", on_click=load_history, width="stretch")
        c3.button("새 공고", on_click=clear_posting, width="stretch")

    c1, c2 = st.columns(2)
    c1.text_input("기업명", key="po_company", placeholder="예: 한빛데이터")
    c2.text_input("채용 직무", key="po_job_title", placeholder="예: 백엔드 개발자(신입)")
    st.text_area("채용공고 본문", key="po_body", height=260, placeholder="채용공고 전체를 붙여넣으세요.")
    with st.expander("담당 업무 · 지원 자격 · 우대사항을 따로 입력 (선택)"):
        st.text_area("담당 업무", key="po_tasks", height=90)
        st.text_area("지원 자격", key="po_qualifications", height=90)
        st.text_area("우대사항", key="po_preferences", height=90)
    with st.expander("URL 또는 PDF에서 공고 가져오기"):
        url = st.text_input("채용공고 URL", placeholder="https://...")
        if st.button("URL에서 텍스트 추출") and url:
            try:
                ss.extracted_text = extract_url_text(url)
            except ExtractionError as e:
                st.error(str(e))
        pdf = st.file_uploader("채용공고 PDF", type=["pdf"])
        if pdf is not None and st.button("PDF에서 텍스트 추출"):
            try:
                ss.extracted_text = extract_pdf_text(pdf.getvalue())
            except ExtractionError as e:
                st.error(str(e))
        if ss.extracted_text:
            st.text_area("추출된 텍스트 (확인 후 사용하세요)", ss.extracted_text, height=200, disabled=True)
            st.button("이 텍스트를 공고 본문으로 사용", on_click=use_extracted, type="primary")

    c1, c2 = st.columns([1, 1])
    if c1.button("공고 저장", width="stretch"):
        store.save_current_posting(current_posting())
        st.success("공고를 저장했습니다.")
    if c2.button("AI 공고 분석 시작", type="primary", width="stretch"):
        run_analysis("채용공고 핵심 역량 분석")

    stale_notice()
    if "posting" in ss.results:
        st.divider()
        st.subheader("분석 결과")
        ui.render_posting(ss.results["posting"])
        st.button("이 공고로 전체 분석 이어하기 →", on_click=go, args=("AI 분석 결과",))


# ---------------------------------------------------------------------------
# 3. 나의 경험 라이브러리
# ---------------------------------------------------------------------------
def experience_form(key: str, exp: Experience | None = None) -> Experience | None:
    e = exp or Experience(title="")
    with st.form(key, clear_on_submit=exp is None):
        c1, c2, c3 = st.columns([3, 2, 2])
        title = c1.text_input("경험명 *", e.title)
        etype = c2.selectbox("경험 유형", EXPERIENCE_TYPES,
                             index=EXPERIENCE_TYPES.index(e.exp_type) if e.exp_type in EXPERIENCE_TYPES else 0)
        period = c3.text_input("수행 기간", e.period, placeholder="2025.03 ~ 2025.06")
        desc = st.text_area("활동 설명 *", e.description, height=80, placeholder="무엇을 왜 했는지")
        c1, c2 = st.columns(2)
        role = c1.text_area("본인이 담당한 역할", e.role, height=80)
        skills = c2.text_area("사용한 기술 및 역량 (쉼표로 구분)", e.skills, height=80, placeholder="Python, 회로 설계, 고객 인터뷰")
        prob = c1.text_area("문제 해결 과정", e.problem_solving, height=80)
        res = c2.text_area("결과 및 성과", e.results, height=80)
        hl = st.text_area("기타 강조하고 싶은 내용", e.highlights, height=60)
        st.caption("* 표시만 필수입니다. 기록한 내용만 분석 근거로 사용되며, AI가 없는 내용을 추가하지 않습니다.")
        if st.form_submit_button("저장" if exp else "경험 추가", type="primary"):
            if not title.strip() or not (desc.strip() or role.strip()):
                st.warning("경험명과 활동 설명(또는 담당 역할)을 입력해 주세요.")
                return None
            return Experience(id=e.id, title=title.strip(), exp_type=etype, period=period, description=desc,
                              role=role, skills=skills, problem_solving=prob, results=res, highlights=hl)
    return None


def page_library() -> None:
    st.title("나의 경험 라이브러리")
    st.caption("여기 등록한 경험과 역량은 저장되어, 지원 기업이나 공고가 바뀌어도 다시 작성할 필요 없이 재사용됩니다.")
    tab_list, tab_new, tab_skill = st.tabs(["등록된 경험", "새 경험 등록", "나의 보유 역량"])

    with tab_list:
        exps = store.list_experiences()
        if not exps:
            st.info("등록된 경험이 없습니다. '새 경험 등록' 탭에서 추가하세요.")
        m = ss.results.get("matching")
        match_by_id = {x.experience_id: x for x in m.experiences} if m else {}
        company = (ss.results["posting"].company or "지원 공고") if "posting" in ss.results else ""
        if m:
            st.caption("'AI 분석 결과'의 경험 매칭을 기준으로, 각 경험이 현재 공고에서 어떻게 쓰일 수 있는지 함께 표시합니다. "
                       "경험을 수정했다면 다시 분석하면 갱신됩니다.")
        types = sorted({e.exp_type for e in exps})
        flt = st.multiselect("유형 필터", types, default=types) if exps else []
        for e in exps:
            if e.exp_type not in flt:
                continue
            with st.container(border=True):
                if ss.editing_id == e.id:
                    updated = experience_form(f"edit_{e.id}", e)
                    if updated:
                        store.update_experience(updated)
                        ss.editing_id = None
                        st.rerun()
                    if st.button("수정 취소", key=f"cancel_{e.id}"):
                        ss.editing_id = None
                        st.rerun()
                    continue
                c1, c2 = st.columns([5, 1])
                c1.markdown(f"**{ui.escape(e.title)}**  \n<span class='meta'>{e.exp_type} · {e.period or '기간 미입력'}</span>",
                            unsafe_allow_html=True)
                c1.markdown(ui.tags(e.skill_tags), unsafe_allow_html=True)
                em = match_by_id.get(e.id)
                if em is not None:
                    comps = [t.competency for t in em.transferable]
                    c1.markdown(f"<span class='meta'>현재 공고({ui.escape(company)}) 기준</span> "
                                + ui.rel_badge(em.relevance_type) + f" <span class='meta'>· 관련성 {em.score:.0f}점</span>"
                                + ("<br><span class='meta'>살릴 수 있는 역량</span> " + ui.tags(comps, "pref") if comps else ""),
                                unsafe_allow_html=True)
                with c1.expander("상세 내용"):
                    for label, val in [("활동 설명", e.description), ("담당 역할", e.role), ("문제 해결", e.problem_solving),
                                       ("결과 및 성과", e.results), ("강조할 내용", e.highlights)]:
                        if val:
                            st.markdown(f"**{label}** — {val}")
                if c2.button("수정", key=f"edit_btn_{e.id}", width="stretch"):
                    ss.editing_id = e.id
                    st.rerun()
                if ss.pending_delete == e.id:
                    if c2.button("삭제 확인", key=f"del_ok_{e.id}", type="primary", width="stretch"):
                        store.delete_experience(e.id)
                        ss.pending_delete = None
                        st.rerun()
                elif c2.button("삭제", key=f"del_{e.id}", width="stretch"):
                    ss.pending_delete = e.id
                    st.rerun()

    with tab_new:
        new = experience_form("new_exp")
        if new:
            store.add_experience(new)
            st.success(f"'{new.title}' 경험을 저장했습니다.")

    with tab_skill:
        st.caption("직접 입력한 역량은 '자기 신고'로, 경험에서 확인된 역량과 구분하여 분석합니다.")
        with st.form("skills_form"):
            c1, c2 = st.columns(2)
            for i, k in enumerate(SKILL_KEYS):
                (c1 if i % 2 == 0 else c2).text_area(SKILL_LABELS[k], key=f"sk_{k}", height=70, help=SKILL_HELP.get(k),
                                                     placeholder=SKILL_HELP.get(k, "").split("예: ")[-1] if k in SKILL_HELP else "")
            if st.form_submit_button("보유 역량 저장", type="primary"):
                store.save_skills(current_skills())
                st.success("보유 역량을 저장했습니다.")


# ---------------------------------------------------------------------------
# 4. AI 분석 결과
# ---------------------------------------------------------------------------
def page_results() -> None:
    st.title("AI 직무·역량 분석 결과")
    c1, c2, c3 = st.columns([2, 1, 1])
    purpose = c1.selectbox("분석 목적", list(ANALYSIS_PURPOSES)[:4], index=3,
                           help="면접 질문은 '면접 준비' 화면에서 생성합니다.")
    if c2.button("분석 실행", type="primary", width="stretch"):
        run_analysis(purpose)
    if c3.button("강제 재분석", width="stretch", help="입력이 같아도 저장된 결과를 쓰지 않고 AI를 다시 호출합니다."):
        run_analysis(purpose, force=True)
    stale_notice()
    states = {s: ("done" if s in ss.results else "pending") for s in STAGE_LABELS}
    st.markdown(ui.step_tracker(states), unsafe_allow_html=True)

    if "posting" not in ss.results:
        st.info("아직 분석 결과가 없습니다. 채용공고와 경험을 입력한 뒤 '분석 실행'을 눌러 주세요.")
        return
    exps = store.list_experiences()
    p = ss.results["posting"]
    t1, t2, t3, t4 = st.tabs(["① 채용공고 분석", "② 추천 경험", "③ 역량 분석", "④ 서류 가산점"])
    with t1:
        ui.render_posting(p)
    with t2:
        if "matching" in ss.results:
            ui.render_matching(ss.results["matching"], p, exps)
        else:
            st.info("경험 매칭 결과가 없습니다. '직무 관련 경험 추천' 이상의 분석을 실행하세요.")
    with t3:
        if "gap" in ss.results:
            ui.render_gap(ss.results["gap"], p, exps)
        else:
            st.info("역량 분석 결과가 없습니다. '부족한 역량 분석'을 실행하세요.")
    with t4:
        render_screening_tab(p)
    download_buttons(exps)


def screening_held(p) -> set[str]:
    """자동 판정 + 사용자가 체크박스로 고친 값을 합쳐 '충족한 항목' 집합을 만든다."""
    auto = auto_held(p.screening, current_skills())
    key = ss.result_hashes.get("posting", "")
    return {rid for rid, v in auto.items() if ss.get(f"sr_{key}_{rid}", bool(v))}


def _company_key(p) -> str:
    return (p.company or ss.po_company or "기업 미상").strip()


def _cutoff_for_report():
    p = ss.results.get("posting")
    if not p or not p.screening.found or ss.get("cut_value") is None or ss.get("cut_company") != _company_key(p):
        return None
    return float(ss.cut_value), float(ss.get("cut_margin", 2.0))


def _save_cutoff(company: str) -> None:
    data = store.get_kv("cutoffs")
    data[company] = {"cutoff": ss.get("cut_value"), "margin": ss.get("cut_margin", 2.0)}
    store.set_kv("cutoffs", data)


def render_cutoff_section(p, held, report) -> None:
    sc = p.screening
    company = _company_key(p)
    saved = store.get_kv("cutoffs").get(company, {})
    # 기업이 바뀌면 입력값을 그 기업의 저장값(또는 공고 명시값)으로 바꾼다
    if ss.get("cut_company") != company:
        ss.cut_company = company
        ss.cut_value = sc.cutoff if sc.cutoff is not None else saved.get("cutoff")
        ss.cut_margin = float(saved.get("margin", 2.0))
    st.markdown("#### 합격선 대비 내 위치")
    c1, c2 = st.columns([2, 1])
    c1.number_input("가산점 합격선(커트라인)", min_value=0.0, max_value=float(report.max_total) or 100.0, step=0.5,
                    key="cut_value", placeholder="예: 12", on_change=_save_cutoff, args=(company,),
                    disabled=sc.cutoff is not None,
                    help="공고에 합격 기준 점수가 있으면 자동으로 들어갑니다. 없으면 작년 합격 후기·기관 발표 등에서 확인한 추정치를 입력하세요.")
    c2.number_input("안정권 여유 점수", min_value=0.0, max_value=10.0, step=0.5, key="cut_margin",
                    on_change=_save_cutoff, args=(company,), help="합격선보다 이만큼 높으면 '안정권'으로 표시합니다.")
    if sc.cutoff is not None:
        st.caption(f"공고에 명시된 기준입니다: “{sc.cutoff_quote}”")
    elif sc.cutoff_note:
        st.caption(f"공고의 선발 기준: {sc.cutoff_note} — 점수 합격선은 공개되지 않아 직접 입력이 필요합니다.")
    else:
        st.caption("대부분의 공기업은 서류 합격선을 공개하지 않아요. 작년 합격자 후기나 기관 발표에서 확인한 추정치를 넣으면 "
                   "기업별로 저장됩니다. 추정치이므로 참고용으로만 쓰세요.")
    if ss.get("cut_value") is None:
        return
    t = target_analysis(sc, held, float(ss.cut_value), float(ss.cut_margin))
    ui.render_target(t, report.max_total)


def render_screening_tab(p) -> None:
    sc = p.screening
    if not sc.found:
        st.info("이 공고에서 서류 전형 가산점 기준을 찾지 못했어요. 공기업·공공기관은 상세 공고문(첨부 PDF)에 가산점표가 "
                "있는 경우가 많으니, '채용공고 분석' 화면에서 PDF로 불러오거나 가산점 부분을 함께 붙여넣은 뒤 다시 분석하세요.")
        return
    key = ss.result_hashes.get("posting", "")
    auto = auto_held(sc, current_skills())
    held = screening_held(p)
    report = compute(sc, held)
    ui.render_screening_summary(report, show_improvements=False)
    render_cutoff_section(p, held, report)
    ui.render_improvements(report)
    st.markdown("#### 항목별 확인")
    st.caption("보유 역량에 적은 자격증·어학 점수로 자동 체크했습니다. 틀린 부분은 직접 고치면 점수가 바로 다시 계산됩니다. "
               "'직접 확인' 항목은 해당되면 체크하세요.")
    cats = list(dict.fromkeys(r.category for r in sc.rules))
    cols = st.columns(min(len(cats), 3))
    caps = {c.category: c.cap for c in sc.caps}
    for i, cat in enumerate(cats):
        with cols[i % len(cols)]:
            cap = caps.get(cat)
            st.markdown(f"**{cat}**" + (f" <span class='meta'>최대 {fmt_points(cap)}점</span>" if cap is not None else ""),
                        unsafe_allow_html=True)
            for r in [x for x in sc.rules if x.category == cat]:
                if not r.verified:
                    st.markdown(f"<span class='meta'>⚠ {ui.escape(r.item)} {fmt_points(r.points)}점 — 공고 원문에서 확인되지 않아 제외</span>",
                                unsafe_allow_html=True)
                    continue
                a = auto.get(r.id)
                tag = "자동 확인" if a else ("직접 확인" if a is None else "")
                st.checkbox(f"{r.item} · {fmt_points(r.points)}점" + (f"  ({tag})" if tag else ""),
                            value=bool(a), key=f"sr_{key}_{r.id}", help=f"공고 원문: {r.evidence_quote}")
    for n in sc.notes:
        st.caption("인정 조건 — " + n)
    st.caption("공고에서 추출한 기준으로 계산한 참고 점수입니다. 자격 유효기간, 동점자 처리, 법정 가점(취업지원대상자 등) 비율 계산은 "
               "반영되지 않을 수 있으니 반드시 기관 공고문 원문으로 최종 확인하세요.")


def download_buttons(exps) -> None:
    st.divider()
    c1, c2 = st.columns(2)
    name = f"취업분석_{(ss.results['posting'].company or 'result').replace(' ', '_')}"
    c1.download_button("결과 다운로드 (Markdown)", to_markdown(ss.results, exps, current_skills(),
                                                      screening_held(ss.results["posting"]),
                                                      ss.get("research") if research_issues() or ss.get("research_company") == _research_company() else None,
                                                      _cutoff_for_report()), f"{name}.md", "text/markdown",
                       width="stretch")
    c2.download_button("결과 다운로드 (JSON)", to_json(ss.results, exps), f"{name}.json", "application/json",
                       width="stretch")


# ---------------------------------------------------------------------------
# 5. 기업 리서치 (인재상 · 최신 뉴스 · 사회 이슈)
# ---------------------------------------------------------------------------
def _research_company() -> str:
    p = ss.results.get("posting")
    return ((p.company if p else "") or ss.po_company or ss.pf_target_company or "").strip()


def _save_values(company: str) -> None:
    data = store.get_kv("custom_values")
    data[company] = ss.get("values_text", "")
    store.set_kv("custom_values", data)


def _load_news(company: str, sample: bool) -> None:
    if sample:
        items, errors = news_mod.load_sample(), []
    else:
        items, errors = news_mod.fetch_all(company, ss.get("industry_query", "").strip())
    data = store.get_kv("news")
    data[company] = {"items": [n.model_dump() for n in items], "errors": errors, "sample": sample,
                     "fetched_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M")}
    store.set_kv("news", data)


def page_research() -> None:
    st.title("기업 리서치")
    st.caption("지원 기업의 인재상, 최신 기업·업계 뉴스, 면접에 나올 만한 사회 이슈를 내 경험과 연결해 정리합니다.")
    p = ss.results.get("posting")
    if p is None:
        st.info("먼저 '채용공고 분석'에서 공고를 분석해 주세요. 기업명과 인재상을 공고에서 가져옵니다.")
        return
    company = _research_company()
    exps = store.list_experiences()

    # 1) 인재상
    st.subheader("① 인재상")
    custom = store.get_kv("custom_values").get(company, "")
    if ss.get("values_company") != company:
        ss.values_company, ss.values_text = company, custom
    with st.expander("인재상 직접 입력·수정 (기업 홈페이지에서 복사해 한 줄에 하나씩)", expanded=not p.core_values):
        st.text_area("인재상", key="values_text", height=110, label_visibility="collapsed",
                     placeholder="예:\n국민의 안전을 최우선으로 생각하는 사람\n동료와 소통하며 함께 성장하는 사람",
                     on_change=_save_values, args=(company,))
        st.caption("직접 입력하면 공고에서 찾은 인재상 대신 이 내용을 씁니다. 비우면 공고의 인재상을 씁니다.")
    lines = [l.strip(" -•·\t") for l in ss.get("values_text", "").splitlines() if l.strip(" -•·\t")]
    values, vsrc = (lines, "직접 입력") if lines else (p.core_values, "채용공고")
    if values:
        st.markdown(f"<span class='meta'>출처: {vsrc}</span> " + ui.tags(values, "req"), unsafe_allow_html=True)
    else:
        st.warning("공고에서 인재상을 찾지 못했어요. 기업 홈페이지의 인재상을 위 칸에 붙여넣어 주세요.")

    # 2) 뉴스
    st.subheader("② 최신 뉴스")
    if ss.get("industry_company") != company:
        ss.industry_company = company
        ss.industry_query = ss.pf_industry.split("·")[0].strip() + " " + (p.job_title.split()[0] if p.job_title else "")
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.text_input("업계 뉴스 검색어", key="industry_query", help="예: 전력 공기업, 반도체 채용, 핀테크")
    c2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if c2.button("최신 뉴스 불러오기", type="primary", width="stretch"):
        with st.spinner("뉴스를 불러오는 중..."):
            _load_news(company, sample=False)
    if c3.button("샘플 뉴스로 체험", width="stretch", help="인터넷 없이 가상의 뉴스로 기능을 체험합니다."):
        _load_news(company, sample=True)
    nd = store.get_kv("news").get(company)
    news_items = [news_mod.NewsItem(**x) for x in nd["items"]] if nd else []
    if nd:
        st.caption(f"{'샘플 뉴스(가상)' if nd['sample'] else '구글 뉴스'} · {nd['fetched_at']} 기준 · {len(news_items)}건. "
                   "제목만 사용하며, 자세한 내용은 기사 원문 링크로 확인하세요.")
        for e in nd["errors"]:
            st.warning(e + (" 기업명이 정확한지 확인하거나 업계 검색어로 찾아보세요." if "뉴스가 없습니다" in e else ""))
    else:
        st.caption("'최신 뉴스 불러오기'를 누르면 기업명·업계 검색어·국내 주요 뉴스를 가져옵니다.")

    # 3) AI 브리핑
    st.subheader("③ AI 리서치 브리핑")
    key = _h("research", PROMPT_VERSION_R, model_name(), ss.result_hashes.get("posting", ""), values,
             [e.model_dump() for e in exps], [n.id for n in news_items])
    if st.button("인재상 가이드 · 이슈 브리핑 만들기", type="primary", disabled=not (values or news_items)):
        cached = store.cache_get(key)
        if cached:
            ss.research = ResearchBrief.model_validate(cached)
        else:
            try:
                client = build_client(settings, use_mock=use_mock())
                with st.spinner("브리핑을 만드는 중..."):
                    ss.research = agents.run_research_agent(client, p, values, vsrc, exps, news_items)
                store.cache_put(key, "research", ss.research.model_dump())
            except Exception as e:
                st.error(f"브리핑을 만들지 못했습니다: {e}")
        ss.research_company = company
    r = ss.get("research")
    if not r or ss.get("research_company") != company:
        st.info("인재상과 뉴스를 준비한 뒤 브리핑을 만들어 보세요. 만들어진 이슈는 '면접 준비'의 PT·토론 주제와 질문에도 반영됩니다.")
        if news_items:
            ui.render_news_list(news_items)
        return
    ui.render_research(r, news_items, exps)


PROMPT_VERSION_R = "r1"


# ---------------------------------------------------------------------------
# 5. 면접 준비
# ---------------------------------------------------------------------------
def page_interview() -> None:
    st.title("AI 맞춤형 면접 준비")
    st.caption("공고 분석, 추천 경험, 역량 분석 결과를 모두 반영합니다. 앞 단계가 없으면 자동으로 먼저 실행합니다.")
    p = ss.results.get("posting")
    detected = [f.name for f in p.interview_formats] if p else []
    if p is not None:
        if p.interview_formats:
            st.markdown("**공고에서 확인된 면접 방식** " + " ".join(
                ui.tags([f"{f.name}" + (f" · {f.detail}" if f.detail else "")], "req") for f in p.interview_formats),
                unsafe_allow_html=True)
        else:
            st.caption("공고에서 면접 방식을 찾지 못했어요. 기업 채용 페이지나 후기를 참고해 준비할 방식을 직접 골라 주세요.")
        if p.org_type == "공기업·공공기관":
            st.caption("공기업·공공기관 공고로 판단되어 블라인드 채용, NCS 직업기초능력, 공공기관 직업윤리를 반영합니다.")
    c1, c2, c3 = st.columns([3, 2, 1.3])
    c1.multiselect("준비할 면접 방식", INTERVIEW_FORMATS, key="interview_formats",
                   placeholder="비워 두면 공고에서 확인된 방식으로 준비" if not detected else ", ".join(detected) + " (공고 기준)",
                   help="비워 두면 공고에서 확인된 방식을, 공고에도 없으면 개별 면접을 준비합니다.")
    c2.slider("개별 면접 질문 수", 3, 15, key="n_questions")
    c3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if research_issues():
        st.caption(f"기업 리서치의 최신 이슈 {len(research_issues())}개를 PT·토론 주제와 질문에 반영합니다.")
    elif p is not None:
        st.caption("'기업 리서치'에서 이슈 브리핑을 만들면 최신 이슈를 반영한 면접 자료를 만들 수 있어요.")
    if c3.button("면접 준비 자료 생성", type="primary", width="stretch"):
        run_analysis("맞춤형 면접 질문 생성")
    stale_notice()
    if "interview" not in ss.results:
        st.info("아직 생성된 면접 준비 자료가 없습니다.")
        return
    exps = store.list_experiences()
    ui.render_interview_formats(ss.results["interview"], ss.results["posting"], exps)
    download_buttons(exps)


{PAGES[0]: page_home, PAGES[1]: page_posting, PAGES[2]: page_library,
 PAGES[3]: page_results, PAGES[4]: page_research, PAGES[5]: page_interview}[ss.page]()
render_sidebar_status()
