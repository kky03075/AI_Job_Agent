"""모의(Mock) LLM 클라이언트.

API 키 없이 프로그램 흐름을 시연·테스트하기 위한 '규칙 기반' 응답기입니다.
실제 AI 분석이 아니며, 키워드 일치 정도로 결과를 만듭니다. (화면에 '데모 모드'로 표시)
실제 LLM과 똑같이 JSON 문자열을 반환하므로 파이프라인·검증 로직을 그대로 통과합니다.
"""
from __future__ import annotations

import json
import re

KNOWN_TECH = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Kotlin", "Go", "SQL", "MySQL",
    "PostgreSQL", "Oracle", "MongoDB", "Redis", "Spring", "Django", "FastAPI", "Flask", "React",
    "Vue", "Node.js", "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Git", "Linux", "TensorFlow",
    "PyTorch", "Pandas", "Excel", "Tableau", "Power BI", "R", "MATLAB", "Simulink", "AutoCAD",
    "SolidWorks", "CATIA", "PLC", "OrCAD", "Altium", "Verilog", "FPGA", "STM32", "Arduino",
    "Figma", "Photoshop", "Illustrator", "GA4", "Google Analytics", "SAP", "ERP", "SPSS", "Notion",
]
STOP = {"경험", "이상", "능력", "가능", "우대", "보유", "관련", "있는", "기반", "활용", "이해", "지식",
        "역량", "사용", "업무", "수행", "통한", "대한", "위한", "또는", "그리고", "가진", "있으신", "분",
        "필수", "전공", "년", "이상인", "등의", "다양한", "원활한", "능숙한", "기본", "실무", "서비스", "프로젝트"}
HEADER = re.compile(r"^\s*[\[【<■●◆▶#]*\s*(.{0,20})\s*[\]】>]*\s*[:：]?\s*$")
BULLET = re.compile(r"^\s*(?:[-•*·▪◦ㆍ○▶]|\d+[.)])\s*")


def _tokens(text: str) -> list[str]:
    raw = re.findall(r"[A-Za-z][A-Za-z0-9+#.]*|[가-힣]{2,}|\d+[가-힣]*", text)
    toks = []
    for t in raw:
        t = re.sub(r"(을|를|이|가|은|는|에|의|와|과|로|으로|에서|및)$", "", t) if re.match(r"[가-힣]", t) else t
        if len(t) >= 2 and t not in STOP:
            toks.append(t)
    return list(dict.fromkeys(toks))


def _overlap(req: str, text: str) -> float:
    toks = _tokens(req)
    if not toks:
        return 0.0
    low = text.lower()
    return sum(1 for t in toks if t.lower() in low) / len(toks)


def _best_sentence(req: str, text: str) -> str:
    sents = [s.strip() for s in re.split(r"\n|(?<!\d)[.!?](?!\d)", text) if s.strip()]
    return max(sents, key=lambda s: _overlap(req, s), default="")


class MockLLMClient:
    is_mock = True

    def complete(self, system: str, user: str, *, task: str, context: dict) -> str:
        handler = getattr(self, f"_{task}")
        return json.dumps(handler(context), ensure_ascii=False)

    # Agent 1 ---------------------------------------------------------------
    def _posting(self, ctx):
        p, profile = ctx["posting_input"], ctx["profile"]
        sections = {"tasks": [], "required": [], "preferred": [], "values": []}
        current = None
        for kind, text in [("tasks", p.tasks), ("required", p.qualifications), ("preferred", p.preferences)]:
            sections[kind] += [BULLET.sub("", l).strip() for l in text.splitlines() if l.strip()]
        screening_lines: list[str] = []
        for line in p.body.splitlines():
            if not line.strip():
                continue
            if current == "screening" and (line.strip().startswith("[") or BULLET.match(line)):
                screening_lines.append(line.strip())
                continue
            m = HEADER.match(line)
            if m and len(line.strip()) <= 22 and not BULLET.match(line):
                head = m.group(1)
                if any(k in head for k in ("가산점", "배점", "평가 기준", "평가기준")):
                    current = "screening"
                elif any(k in head for k in ("전형", "절차", "채용 과정")):
                    current = None
                elif any(k in head for k in ("인재상", "이런 분", "핵심가치", "핵심 가치", "조직문화")):
                    current = "values"
                elif "우대" in head:
                    current = "preferred"
                elif any(k in head for k in ("자격", "필수", "요건")):
                    current = "required"
                elif "업무" in head or "담당" in head:
                    current = "tasks"
                else:
                    current = None
                continue
            if current:
                sections[current].append(BULLET.sub("", line).strip())
        full = p.combined_text()
        tech = [t for t in KNOWN_TECH if re.search(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", full, re.I)]
        reqs = []
        for cat, key in (("필수", "required"), ("우대", "preferred")):
            for line in sections[key][:8]:
                imp = (4 if cat == "필수" else 2) + (1 if re.search("필수|반드시|능숙", line) else 0)
                reqs.append({"name": line[:40], "category": cat, "source": "명시", "evidence_quote": line,
                             "importance": min(imp, 5), "reason": f"공고의 {'지원 자격' if cat == '필수' else '우대사항'} 항목"})
        return {
            "company": p.company or profile.target_company,
            "job_title": p.job_title or profile.desired_job,
            "summary": f"[데모 모드] 공고에서 담당 업무 {len(sections['tasks'])}개, 필수 {len(sections['required'])}개, "
                       f"우대 {len(sections['preferred'])}개 항목을 규칙 기반으로 추출했습니다.",
            "main_tasks": sections["tasks"][:8],
            "requirements": reqs,
            "tech_stack": tech,
            "keywords": [w for w in _tokens(" ".join(sections["tasks"])) if w not in tech][:6],
            "core_values": sections["values"][:6],
            "org_type": "공기업·공공기관" if re.search(r"공사|공단|공공기관|NCS|블라인드", full) else "사기업",
            "interview_formats": self._formats(full),
            "screening": self._screening(screening_lines),
            "inferred_notes": [],
            "conflicts": [],
        }

    @staticmethod
    def _formats(full):
        found = {}
        for line in full.splitlines():
            if "면접" not in line:
                continue
            q = line.strip()
            for name, pat in (("PT 면접", r"PT|프레젠테이션|발표\s*면접"), ("토론 면접", r"토론"),
                              ("상황 면접", r"상황\s*면접|롤플레이|SJT"),
                              ("개별 면접", r"인성\s*면접|직무\s*면접|임원\s*면접|다대일|1\s*:\s*1")):
                m = re.search(pat, q)
                if m and name not in found:
                    stage = re.findall(r"(\d차)\s*면접[^→]*?" + re.escape(m.group(0)), q)
                    found[name] = {"name": name, "source": "명시", "detail": f"{stage[0]} 면접" if stage else "",
                                   "evidence_quote": q}
        return list(found.values())

    @staticmethod
    def _screening(lines):
        rules, caps, notes = [], [], []
        cat, group = "기타", ""
        for raw in lines:
            line = BULLET.sub("", raw).strip()
            head = re.match(r"^\[(.+?)\]\s*(.*)$", line)
            if head:
                cat, rest = head.group(1).strip(), head.group(2)
                cap = re.search(r"최대\s*(\d+(?:\.\d+)?)\s*점", rest)
                if cap:
                    caps.append({"category": cat, "cap": float(cap.group(1)), "evidence_quote": raw})
                group = cat if (re.search(r"1개만|최상위|최고", rest) or cat == "어학") else ""
                if rest.strip("() "):
                    notes.append(f"{cat}: {rest.strip('() ')}")
                continue
            m = re.match(r"^(.+?)\s*[:：]\s*(\d+(?:\.\d+)?)\s*점", line)
            if not m:
                continue
            item, pts = m.group(1).strip(), float(m.group(2))
            rule = {"category": cat, "item": item, "points": pts, "group": group, "evidence_quote": raw,
                    "aliases": [], "test": "", "min_score": None, "min_level": ""}
            lang = re.match(r"(TOEIC Speaking|TOEIC|TEPS|TOEFL|OPIc)\s*([A-Za-z0-9]+)", item)
            if lang:
                rule["test"] = lang.group(1)
                if lang.group(2).isdigit():
                    rule["min_score"] = float(lang.group(2))
                else:
                    rule["min_level"] = lang.group(2).upper()
            if "한국사능력검정시험" in item:
                rule["aliases"] = [item.replace("한국사능력검정시험", "한국사"), item.replace("한국사능력검정시험", "한능검")]
            if "지역인재" in item:
                rule["aliases"] = ["지역인재"]
            rules.append(rule)
        return {"found": bool(rules), "caps": caps, "rules": rules, "notes": notes}

    # 직무와 무관해 보이는 경험에서도 찾을 수 있는 공통 역량 (데모용 키워드 규칙)
    TRANSFER_RULES = [
        ("고객 요구 파악·응대", r"고객|손님|응대|문의|민원|주문", ["고객", "커뮤니케이션", "소통", "협의", "요구사항"]),
        ("팀 협업·의견 조율", r"팀|협업|함께|조율|회의|팀원", ["협업", "팀", "커뮤니케이션", "소통"]),
        ("리더십·운영 기획", r"리더|운영|기획|총무|회장|주도", ["리더", "기획", "주도", "운영"]),
        ("책임감·마감 관리", r"마감|정산|책임|매일|일정|관리", ["책임", "일정", "관리", "끝까지"]),
        ("문제 개선 실행력", r"개선|도입|줄였|단축|높아|해결", ["개선", "문제", "해결", "최적화"]),
        ("설명·전달력", r"교육|가르|스터디|멘토|발표|안내", ["교육", "발표", "전달", "커뮤니케이션", "소통"]),
    ]

    def _transferable(self, e, posting):
        text = e.full_text()
        sents = [x.strip() for x in re.split(r"\n|(?<!\d)[.!?](?!\d)", text) if x.strip()]
        targets = ([("인재상", v, "") for v in posting.core_values]
                   + [("요구 역량", r.name, r.id) for r in posting.requirements]
                   + [("업무", t, "") for t in posting.main_tasks])
        out = []
        for comp, pat, hints in self.TRANSFER_RULES:
            ev = next((x for x in sents if re.search(pat, x)), "")
            if not ev:
                continue
            tgt = next((t for t in targets if any(h in t[1] for h in hints)), None)
            if not tgt:
                continue
            out.append({"competency": comp, "target": f"{tgt[0]}: {tgt[1]}", "requirement_id": tgt[2],
                        "evidence": ev,
                        "how_to_use": f"'{e.title}' 경험을 '{comp}' 사례로 소개하고, "
                                      f"공고의 '{tgt[1][:30]}'에 어떻게 쓰일지로 마무리하세요."})
            if len(out) == 3:
                break
        return out

    # Agent 2 ---------------------------------------------------------------
    def _matching(self, ctx):
        posting, exps = ctx["posting"], ctx["experiences"]
        out = []
        for e in exps:
            text = e.full_text()
            matches, comps = [], []
            for r in posting.requirements:
                ov = _overlap(r.name, text)
                level = "강함" if ov >= 0.5 else "부분" if ov >= 0.25 else "없음"
                if level != "없음":
                    matches.append({"requirement_id": r.id, "level": level, "evidence": _best_sentence(r.name, text)})
                    comps.append(r.name)
            out.append({
                "experience_id": e.id, "matches": matches, "related_competencies": comps[:4],
                "recommendation_reason": f"[데모] 요구 역량 {len(matches)}개와 키워드가 일치합니다." if matches
                else "[데모] 요구 역량과 일치하는 키워드가 없습니다.",
                "transferable": self._transferable(e, posting),
                "emphasis_points": [f"'{e.title}'에서 맡은 역할: {e.role}"] if e.role else
                ["담당 역할과 성과를 구체적으로 보완해 보세요."],
            })
        return {"experiences": out, "overall_comment": "[데모 모드] 키워드 일치 기반 결과입니다."}

    # Agent 3 ---------------------------------------------------------------
    def _gap(self, ctx):
        posting, matching, skills = ctx["posting"], ctx["matching"], ctx["skills"]
        skill_text = " ".join(skills.model_dump().values())
        titles = {e.id: e.title for e in ctx["experiences"]}

        def action_for(r, status, ids, in_skills):
            short = r.name if len(r.name) <= 25 else r.name[:25] + "…"
            if status == "확인됨":
                return f"'{titles.get(ids[0], '근거 경험')}'을(를) 면접에서 '{short}'의 대표 사례로 준비하세요."
            if status == "추가확인필요" and ids:
                return (f"'{titles.get(ids[0], '관련 경험')}' 기록에 '{short}'을(를) 어디까지 했는지 "
                        "(사용한 기능, 규모, 결과)를 한두 문장 추가하세요.")
            if status == "추가확인필요" and in_skills:
                return f"보유 역량에 적은 '{short}'을(를) 실제로 써 본 경험을 경험 라이브러리에 등록하세요."
            return f"'{short}' 관련 경험이 있다면 등록하고, 없다면 2~4주짜리 작은 실습으로 근거를 만드세요."
        out, need = [], []
        for r in posting.requirements:
            best, ids, ev = "없음", [], ""
            for em in matching.experiences:
                for m in em.matches:
                    if m.requirement_id == r.id and m.verified:
                        if m.level == "강함" or best == "없음":
                            best = m.level if best != "강함" else best
                            ids.append(em.experience_id); ev = m.evidence
            in_skills = _overlap(r.name, skill_text) >= 0.5
            if best == "강함":
                status, src = "확인됨", "경험+직접입력" if in_skills else "경험"
            elif best == "부분" or in_skills:
                status = "추가확인필요"
                src = "경험+직접입력" if best == "부분" and in_skills else ("경험" if best == "부분" else "직접입력")
            else:
                status, src = "미확인", "없음"
            pr = {"확인됨": 1, "추가확인필요": 3, "미확인": 4}[status] + (1 if r.category == "필수" and status != "확인됨" else 0)
            out.append({"requirement_id": r.id, "status": status, "evidence_source": src,
                        "evidence": ev or ("보유 역량에 직접 입력됨" if in_skills else "등록된 정보에서 근거를 찾지 못함"),
                        "related_experience_ids": sorted(set(ids)), "priority": min(pr, 5),
                        "action": action_for(r, status, ids, in_skills)})
            if status != "확인됨":
                need.append(r.name)
        return {"assessments": out,
                "learning_directions": [{"competency": n, "direction": "공식 자료로 기초를 다지고 작은 실습 결과물을 만드세요.",
                                         "resource_type": "온라인 강의·실습"} for n in need[:3]],
                "project_suggestions": [{"title": "보완 역량 미니 프로젝트",
                                         "description": "보완이 필요한 역량을 직접 사용하는 2~4주 규모 프로젝트를 수행하고 결과를 기록하세요.",
                                         "target_competencies": need[:3]}] if need else [],
                "summary": f"[데모 모드] 확인됨 {len(out) - len(need)}개, 보완·확인 필요 {len(need)}개."}

    # 기업 리서치 ----------------------------------------------------------------
    def _research(self, ctx):
        posting, values, exps, news = ctx["posting"], ctx["values"], ctx["experiences"], ctx["news"]
        public = posting.org_type == "공기업·공공기관"
        org = posting.company or "지원 기업"
        guides, used_exp, used_sent = [], set(), set()
        for v in values:
            toks = [t for t in _tokens(v) if len(t) >= 2]
            best, ev, score = None, "", 0
            for e in exps:
                for sent in re.split(r"\n|(?<!\d)[.!?](?!\d)", e.full_text()):
                    sent = sent.strip()
                    hit = sum(1 for t in toks if t in sent)
                    hit += sum(1 for k, pat in (("소통", r"팀|함께|교육|설명|안내|소통"), ("책임", r"마감|정산|점검|끝까지|책임"),
                                                 ("안전", r"안전|점검|보호"), ("고객", r"고객|손님|응대|어르신"),
                                                 ("성장", r"교육|스터디|배우|수료"), ("원칙", r"수칙|규정|점검표|원칙"))
                               if k in v and re.search(pat, sent))
                    if e.id in used_exp:
                        hit -= 1.5
                    if sent in used_sent or sent == e.title or len(sent) < 12:
                        continue
                    if sent and hit > score:
                        best, ev, score = e, sent, hit
            g = {"value": v, "meaning": f"{org}에서 '{v}'은(는) 업무 중 이 가치를 행동으로 보여 주는 사람을 뜻합니다.",
                 "interview_tip": "추상적인 다짐보다 실제 행동 한 가지를 구체적으로 말하세요."}
            if best:
                used_exp.add(best.id); used_sent.add(ev)
                g.update(experience_ids=[best.id], evidence=ev,
                         resume_sentence=f"'{best.title}'에서 {ev.rstrip('.')}. 이처럼 [이 경험에서 배운 점]을 바탕으로 '{v}'의 자세로 일하겠습니다.")
            else:
                g["resume_sentence"] = "[이 인재상을 보여 주는 경험]을 경험 라이브러리에 기록하면 예시 문장을 만들 수 있어요."
            guides.append(g)
        issues = []
        for n in news:
            if n.kind == "사회":
                why = f"{'공공기관' if public else '기업'}의 사회적 역할과 연결해 질문받을 수 있는 이슈입니다."
                pts = ["이슈의 원인과 현황을 한 문장으로 정리", "서로 다른 입장(찬성/우려)을 모두 언급",
                       f"{org}·직무가 기여할 수 있는 점으로 마무리"]
                qs = [f"'{n.title.replace('[가상] ', '')}'에 대해 어떻게 생각하나요?",
                      "이 문제에 우리 기관(회사)이 할 수 있는 역할은 무엇일까요?"]
            else:
                why = f"{org}의 사업·업계 동향으로, 지원 동기와 입사 후 포부에 활용할 수 있습니다."
                pts = ["이 소식이 담당 업무에 주는 영향", "내 경험 중 관련된 역량 연결", "입사 후 기여할 수 있는 점"]
                qs = [f"최근 '{n.title.replace('[가상] ', '')}' 소식을 알고 있나요? 어떻게 생각하나요?",
                      "이와 관련해 입사 후 어떤 역할을 하고 싶나요?"]
            issues.append({"kind": n.kind, "title": n.title.replace("[가상] ", ""), "news_ids": [n.id],
                           "summary": f"[데모] 헤드라인 기준: {n.title}", "why_it_matters": why,
                           "talking_points": pts, "expected_questions": qs})
        return {"value_guides": guides, "issues": issues[:12]}

    # Agent 4 ---------------------------------------------------------------
    def _interview(self, ctx):
        posting, matching, gap, exps, n = (ctx["posting"], ctx["matching"], ctx["gap"],
                                           ctx["experiences"], ctx["n_questions"])
        by_id = {e.id: e for e in exps}
        top = [by_id[i] for i in matching.top3 if i in by_id] or exps[:3]
        rm = posting.req_map()
        reqs = posting.requirements
        gaps = sorted([a for a in gap.assessments if a.status != "확인됨"],
                      key=lambda a: (a.status != "미확인", -a.priority))
        job = posting.job_title or "지원 직무"
        task0 = posting.main_tasks[0] if posting.main_tasks else f"{job} 업무"

        def clip(t, n=90):
            t = (t or "").strip().rstrip(".")
            return t if len(t) <= n else t[:n] + "…"

        def fill(v, blank):
            return clip(v) if v and v.strip() else f"[{blank}]"

        def result_sent(r):
            r = clip(r)
            if not r:
                return "그 결과 [구체적 성과 수치]를 얻었습니다."
            return f"그 결과 {r}." if r.endswith("다") else f"그 결과 '{r}'(이)라는 성과를 얻었습니다."

        def intro(e):
            return f"{e.period + '에 ' if e.period else ''}진행한 '{e.title}' 경험을 말씀드리겠습니다. "

        def exp_answer(e, kind):
            role, prob, res, hl = e.role.strip(), e.problem_solving.strip(), e.results.strip(), e.highlights.strip()
            close = f"이 경험을 바탕으로 입사 후 {clip(task0, 40)} 업무에서도 기여하겠습니다."
            cautions = []
            if kind == 1:   # 역할·기여
                steps = [{"step": "상황", "content": fill(e.description, "활동 배경")},
                         {"step": "내 역할", "content": fill(role, "맡은 역할")},
                         {"step": "핵심 기여", "content": fill(prob or hl, "가장 크게 기여한 일")},
                         {"step": "결과", "content": fill(res, "결과·성과 수치")},
                         {"step": "직무 연결", "content": f"'{clip(task0, 40)}' 업무와 연결"}]
                ans = (intro(e) + f"{fill(e.description, '활동 배경')}. 저는 {fill(role, '맡은 역할')} 역할을 맡았습니다. "
                       f"제가 가장 크게 기여한 부분을 말씀드리면, {fill(prob or hl, '가장 크게 기여한 일')}. "
                       + result_sent(res) + " " + close)
            elif kind == 2:  # 문제 해결
                steps = [{"step": "문제 상황", "content": fill(prob, "어떤 문제가 있었는지")},
                         {"step": "원인 분석", "content": "[문제의 원인을 어떻게 찾았는지] — 기록에 없으면 직접 채우기"},
                         {"step": "해결 행동", "content": fill(prob, "해결 방법")},
                         {"step": "결과", "content": fill(res, "개선 결과 수치")},
                         {"step": "배운 점", "content": "[이후 비슷한 문제를 예방한 방법]"}]
                ans = (intro(e) + f"당시 가장 어려웠던 문제는 이것이었습니다. {fill(prob, '문제 상황과 해결 과정')}. "
                       f"원인을 찾기 위해 [원인을 분석한 방법]을 사용했습니다. "
                       + result_sent(res) + " "
                       f"이 경험으로 [배운 점]을 얻었고, {clip(task0, 40)} 업무에서도 문제의 원인부터 확인하는 방식으로 일하겠습니다.")
                if not prob:
                    cautions.append("문제 해결 과정이 기록에 없어 답변이 추상적일 수 있습니다.")
            else:            # 협업
                steps = [{"step": "협업 환경", "content": fill(e.description, "팀 구성과 진행 방식")},
                         {"step": "의견 차이", "content": "[어떤 점에서 의견이 달랐는지] — 기록에 없으므로 직접 채우기"},
                         {"step": "조율 방법", "content": fill(hl, "의견을 조율한 구체적 방법")},
                         {"step": "결과", "content": "[조율 후 결과와 팀 분위기 변화]"},
                         {"step": "직무 연결", "content": "입사 후 협업 방식"}]
                ans = (intro(e) + f"{fill(e.description, '팀 구성')}. 진행 중 [어떤 점에서 의견이 달랐는지]로 팀원과 의견이 갈린 적이 있습니다. "
                       f"저는 {fill(hl, '의견을 조율한 방법')}. "
                       f"그 결과 [조율 후 결과]. 입사 후에도 근거를 공유하며 합의하는 방식으로 협업하겠습니다.")
                cautions.append("의견 충돌 사례가 기록에 없습니다. 실제 사례를 떠올려 [대괄호]를 채우세요.")
            if not res:
                cautions.append("결과·성과가 기록에 없습니다. 수치나 변화를 확인해 [대괄호]를 채우세요.")
            return steps, ans, cautions

        qs = []
        for i in range(n):
            kind = i % 5
            e = top[(i // 5) % len(top)] if top else None
            r = reqs[(i // 5) % len(reqs)] if reqs else None
            q = {"related_experience_ids": [e.id] if e else [], "related_requirement_ids": [],
                 "keywords": [t for t in posting.tech_stack if e and t.lower() in e.full_text().lower()][:3]
                 or posting.keywords[:3]}
            if kind == 0 and r:
                ev = next((m.evidence for em in matching.experiences for m in em.matches
                           if m.requirement_id == r.id and m.verified and m.evidence), "")
                src = next((by_id[em.experience_id] for em in matching.experiences for m in em.matches
                            if m.requirement_id == r.id and m.verified), e)
                q.update(qtype="직무·기술", question=f"공고의 '{r.name}' 역량을 실제로 활용해 본 경험을 설명해 주세요.",
                         related_requirement_ids=[r.id], related_experience_ids=[src.id] if src else [],
                         intent="요구 역량을 실제 수행 경험으로 증명할 수 있는지 확인")
                q["answer_steps"] = [{"step": "결론", "content": f"'{src.title}'에서 이 역량을 사용했다고 먼저 답하기" if src else "[관련 경험]"},
                                     {"step": "근거 경험", "content": clip(ev) or "[구체적인 사용 사례]"},
                                     {"step": "결과", "content": fill(src.results if src else "", "결과")},
                                     {"step": "적용 방안", "content": f"'{clip(task0, 40)}' 업무에 적용할 방법"}]
                q["sample_answer"] = (f"네, '{src.title if src else '[관련 경험]'}'에서 {r.name} 역량을 활용했습니다. "
                                      + (f"구체적으로 {clip(ev)}. " if clip(ev).endswith("다")
                                         else f"구체적으로 {clip(ev) or '[구체적인 사용 사례]'}을(를) 활용해 작업했습니다. ")
                                      + result_sent(src.results if src else "") + " "
                                      f"입사 후에는 이 경험을 {clip(task0, 40)} 업무에 바로 적용하겠습니다.")
                q["follow_ups"] = ["그 기술을 선택한 이유는 무엇인가요?", "다시 한다면 무엇을 다르게 하시겠어요?"]
                q["cautions"] = [] if ev else ["이 역량의 근거가 경험 기록에서 약합니다. 사례를 먼저 정리하세요."]
            elif kind in (1, 2, 3) and e:
                spec = {1: ("프로젝트·경험", f"'{e.title}'에서 본인이 맡은 역할과 가장 크게 기여한 부분은 무엇인가요?",
                            "본인의 실제 기여도와 역할 범위 확인", "역할 수행"),
                        2: ("문제 해결", f"'{e.title}' 진행 중 겪은 가장 어려운 문제와 해결 과정을 말씀해 주세요.",
                            "문제를 정의하고 해결하는 사고 과정 확인", "문제를 해결하는"),
                        3: ("협업·의사소통", f"'{e.title}'에서 팀원과 의견이 달랐던 경험이 있다면 어떻게 조율했나요?",
                            "협업 태도와 갈등 조율 방식 확인", "팀원과 협업하는")}[kind]
                steps, ans, cautions = exp_answer(e, kind)
                q.update(qtype=spec[0], question=spec[1], intent=spec[2], answer_steps=steps, sample_answer=ans,
                         follow_ups=["그 과정에서 가장 많이 배운 점은 무엇인가요?", "결과를 어떻게 측정했나요?"],
                         cautions=cautions)
            else:
                g = gaps[(i // 5) % len(gaps)] if gaps else None
                name = rm[g.requirement_id].name if g else f"{job} 전문성"
                q.update(qtype="추가 확인 역량", question=f"'{name}' 역량은 어떻게 준비하고 계신가요?",
                         related_requirement_ids=[g.requirement_id] if g else [], related_experience_ids=[],
                         intent="경험이 부족한 역량에 대한 학습 의지와 계획 확인")
                rel = by_id.get(g.related_experience_ids[0]) if g and g.related_experience_ids else e
                if g and g.status == "추가확인필요":
                    q["question"] = f"'{name}' 역량을 어느 수준까지 다룰 수 있는지 구체적으로 말씀해 주세요."
                    q["intent"] = "관련 경험은 있으나 수행 수준이 불분명한 역량의 깊이 확인"
                    q["related_experience_ids"] = [rel.id] if rel else []
                    q["answer_steps"] = [{"step": "수준 요약", "content": "[할 수 있는 것 / 아직 부족한 것]을 한 문장으로"},
                                         {"step": "근거 경험", "content": clip(g.evidence) or "[관련 경험]"},
                                         {"step": "보완 중인 부분", "content": "[현재 학습 중인 내용]"},
                                         {"step": "입사 후 적용", "content": f"'{clip(task0, 40)}' 업무에서 활용"}]
                    q["sample_answer"] = (f"{name}은(는) "
                                          f"'{rel.title if rel else '[관련 경험]'}'에서 직접 다뤄 봤습니다. "
                                          f"구체적으로 {clip(g.evidence) or '[관련 사례]'}. "
                                          f"[할 수 있는 수준]까지는 혼자 할 수 있지만, [아직 부족한 부분]은 더 익혀야 한다고 생각해 "
                                          f"[학습 방법]으로 보완하고 있습니다. 입사 후 {clip(task0, 40)} 업무에서 빠르게 실무 수준으로 끌어올리겠습니다.")
                    q["cautions"] = ["할 수 있는 범위를 과장하지 말고, 근거 경험의 범위 안에서 말하세요.",
                                     "역량 분석에서 '추가 확인 필요'였던 역량입니다. 경험 기록에 수행 수준을 보완하면 분석이 정확해집니다."]
                else:
                    q["answer_steps"] = [{"step": "솔직한 현황", "content": "실무 경험은 아직 없다고 인정하기"},
                                         {"step": "연결 경험", "content": f"'{e.title}' 경험과의 공통점" if e else "[관련 경험]"},
                                         {"step": "학습 계획", "content": "[구체적인 학습 방법과 기간]"},
                                         {"step": "입사 후 적용", "content": f"'{clip(task0, 40)}' 업무에서 활용 계획"}]
                    link = f"'{e.title}'에서 {fill(e.role, '맡은 역할')} 역할을 하며" if e else "[관련 경험]에서"
                    q["sample_answer"] = (f"{name}은(는) 아직 직접 다뤄 본 경험이 없습니다. 다만 {link} "
                                          f"비슷한 방식의 작업을 경험했습니다. 현재 [구체적인 학습 방법]으로 준비하고 있으며, "
                                          f"[목표 시점]까지 [작은 결과물]을 만들어 볼 계획입니다. 입사 후 빠르게 익혀 "
                                          f"{clip(task0, 40)} 업무에 기여하겠습니다.")
                    q["cautions"] = ["해본 적 없는 경험을 해본 것처럼 말하지 마세요. 솔직함 + 구체적 계획이 더 좋은 평가를 받습니다."]
                q["follow_ups"] = ["지금까지 공부한 내용 중 기억에 남는 것은 무엇인가요?", "학습한 내용을 증명할 결과물이 있나요?"]
            q["answer_guide"] = {"직무·기술": "결론(사용 경험 있음) → 근거 사례 → 업무 적용 순서로 짧고 명확하게",
                                 "프로젝트·경험": "팀 전체가 아닌 '내가 한 일'을 중심으로",
                                 "문제 해결": "문제 원인 분석 과정을 구체적으로, 결과는 수치로",
                                 "협업·의사소통": "갈등 자체보다 조율 방법과 결과에 초점",
                                 "추가 확인 역량": "부족함을 인정하고 구체적 학습 계획으로 신뢰 주기"}[q["qtype"]]
            qs.append(q)
        formats = ctx.get("formats") or ["개별 면접"]
        public = posting.org_type == "공기업·공공기관"
        if public and qs:
            qs[-1] = {"qtype": "문제 해결",
                      "question": "업무 중 규정과 효율이 충돌한다면 어떻게 하시겠습니까? 공공기관 직원으로서의 기준을 말씀해 주세요.",
                      "intent": "공공기관 직업윤리(청렴·공정·원칙 준수) 확인",
                      "related_experience_ids": [], "related_requirement_ids": [], "keywords": ["원칙", "청렴", "보고"],
                      "answer_guide": "원칙 준수를 기본으로, 혼자 판단하지 않고 보고·협의하는 절차를 강조",
                      "answer_steps": [{"step": "원칙", "content": "규정을 먼저 지킨다는 기준 제시"},
                                       {"step": "절차", "content": "상급자 보고와 관련 부서 협의"},
                                       {"step": "대안", "content": "규정 안에서 효율을 높일 방법 찾기"},
                                       {"step": "경험 연결", "content": "[원칙을 지켰던 실제 경험]"}],
                      "sample_answer": ("저는 규정을 지키는 것이 공공기관 직원의 가장 기본이라고 생각합니다. 효율 때문에 규정을 어기면 "
                                        "당장은 빨라도 국민의 신뢰를 잃을 수 있기 때문입니다. 그런 상황이 생기면 먼저 상급자에게 보고하고, "
                                        "규정 안에서 처리 속도를 높일 수 있는 방법을 관련 부서와 함께 찾겠습니다. "
                                        "실제로 [원칙을 지켰던 경험]에서도 같은 방식으로 문제를 해결했습니다."),
                      "follow_ups": ["상사가 관행이라며 규정에 어긋난 처리를 지시하면 어떻게 하겠습니까?",
                                     "규정이 현실과 맞지 않는다고 느끼면 어떻게 개선을 제안하겠습니까?"],
                      "cautions": ["블라인드 채용: 답변에 학교명·출신 지역·가족 정보를 넣지 마세요."]}
        task = posting.main_tasks[0] if posting.main_tasks else f"{job} 업무"
        task2 = posting.main_tasks[1] if len(posting.main_tasks) > 1 else task
        lens = "국민 안전과 서비스 품질" if public else "고객 만족과 업무 효율"
        ex_titles = [e.title for e in top][:2] or ["[관련 경험]"]

        pt = []
        if "PT 면접" in formats:
            for t, basis in ((task, "공고 업무 기반"), (task2, "공고 업무 기반")):
                pt.append({"title": f"'{t}' 업무에서 {lens}을(를) 높이기 위한 개선 방안을 제시하시오",
                           "basis": basis,
                           "background": f"공고의 주요 업무인 '{t}'을(를) 수행할 때 생길 수 있는 문제를 정의하고, "
                                         "신입사원으로서 실행 가능한 개선 방안을 제시하는 과제입니다.",
                           "structure": [{"step": "현황 분석", "content": f"'{t}' 업무의 현재 방식과 이해관계자"},
                                         {"step": "문제 정의", "content": "가장 중요한 문제 1~2개를 근거와 함께 제시"},
                                         {"step": "해결 방안", "content": "단기(바로 실행) / 중장기 방안을 나눠 제시"},
                                         {"step": "기대 효과", "content": f"{lens} 측면의 효과"},
                                         {"step": "실행 계획", "content": "신입사원으로서 내가 먼저 할 일"}],
                           "key_points": [f"'{x}' 경험을 해결 방안의 근거로 활용" for x in ex_titles],
                           "expected_questions": ["제시한 방안의 가장 큰 한계는 무엇인가요?",
                                                  "예산이 절반이라면 무엇을 먼저 하겠습니까?",
                                                  "이 방안에 반대하는 이해관계자는 누구이고 어떻게 설득하겠습니까?"],
                           "time_plan": "예시: 준비 30분(분석 5분·구성 10분·자료 15분) / 발표 5분 + 질의응답 10분"})
        issues = ctx.get("issues") or []
        if "PT 면접" in formats and issues:
            it = issues[0]
            pt.insert(0, {"title": f"최근 이슈 '{it['title']}'와 관련해 {posting.company or '우리 기관'}이 할 수 있는 역할을 제시하시오",
                          "basis": "최신 이슈 기반", "background": it.get("summary", ""),
                          "structure": [{"step": "이슈 요약", "content": "헤드라인 기준 사실만 정리"},
                                        {"step": "기관 관련성", "content": it.get("why_it_matters", "")},
                                        {"step": "역할 제안", "content": "단기·중장기 역할 2~3가지"},
                                        {"step": "기대 효과", "content": f"{lens} 측면"}],
                          "key_points": [f"'{x}' 경험 연결" for x in ex_titles],
                          "expected_questions": ["이 이슈의 반대 입장은 무엇이라고 보나요?", "가장 먼저 해야 할 일은 무엇인가요?"],
                          "time_plan": "예시: 준비 20분 / 발표 5분 + 질의응답 10분"})
            pt = pt[:3]
        disc = []
        if "토론 면접" in formats:
            disc.append({"title": f"'{task}' 업무에 AI·자동화 도입을 확대해야 한다",
                         "kind": "찬반형",
                         "pro_points": ["반복 업무 시간을 줄여 핵심 업무에 집중", "사람의 실수로 생기는 오류 감소",
                                        "데이터 기반 의사결정 가능"],
                         "con_points": ["도입·유지 비용과 초기 시행착오", "오류 발생 시 책임 소재 불분명",
                                        "현장 경험과 숙련 노하우가 약해질 위험"],
                         "strategy": f"'{ex_titles[0]}' 경험을 근거로 들며, 찬반 중 하나만 고집하기보다 "
                                     "'단계적 도입' 같은 절충안을 제시해 논의를 정리하는 역할을 노려 보세요.",
                         "good_behaviors": ["상대 의견을 요약한 뒤 내 의견 말하기", "근거(경험·사례)를 붙여 짧게 발언",
                                            "논의가 흐트러지면 쟁점을 정리"],
                         "avoid": ["상대 말을 끊거나 비판만 하기", "혼자 발언 시간을 독점하기", "끝까지 한 번도 말하지 않기"]})
            disc.append({"title": f"신입사원이 {job} 업무에 빠르게 적응하도록 돕는 방안",
                         "kind": "해결방안형",
                         "pro_points": ["방안 A: 선배 1:1 멘토링 제도", "업무 질문을 부담 없이 할 수 있음",
                                        "조직 문화까지 함께 전수"],
                         "con_points": ["방안 B: 업무 매뉴얼·사례집 정비", "누구에게나 같은 품질의 정보",
                                        "선배의 업무 부담이 적음"],
                         "strategy": "두 방안의 장점을 합친 '매뉴얼 + 정기 멘토링' 절충안을 제시하고, 실행 순서를 정리하세요.",
                         "good_behaviors": ["평가 기준(비용·효과·실행 가능성)을 먼저 제안", "다른 사람의 아이디어를 발전시키기"],
                         "avoid": ["정답을 미리 정해 놓고 설득만 하기"]})
        sit = []
        if "상황 면접" in formats:
            cases = ([("민원인이 규정상 불가능한 요청을 강하게 요구하며 화를 낸다면 어떻게 하겠습니까?", "대국민 응대 태도, 원칙 준수"),
                      ("선배가 관행이라며 규정과 다른 방식으로 처리하라고 한다면 어떻게 하겠습니까?", "청렴·직업윤리, 조직 내 소통")]
                     if public else
                     [("마감 직전, 동료의 작업에서 큰 오류를 발견했다면 어떻게 하겠습니까?", "책임감, 협업, 우선순위 판단"),
                      ("고객이 계약 범위 밖의 요청을 급하게 요구한다면 어떻게 하겠습니까?", "고객 응대, 조직 기준 준수")])
            for q, ev in cases:
                sit.append({"situation": q, "evaluates": ev,
                            "answer_steps": [{"step": "상황 파악", "content": "감정보다 사실과 요청 내용을 먼저 확인"},
                                             {"step": "원칙 확인", "content": "규정·기준상 가능한 범위 확인"},
                                             {"step": "대응", "content": "가능한 대안 제시, 필요 시 상급자 보고"},
                                             {"step": "마무리", "content": "결과 공유와 재발 방지"}],
                            "sample_answer": ("먼저 상대의 이야기를 끝까지 듣고 무엇을 원하는지 정확히 확인하겠습니다. "
                                              "그다음 규정상 가능한 범위를 확인하고, 불가능한 부분은 이유를 설명하며 가능한 대안을 제시하겠습니다. "
                                              "제 선에서 판단하기 어려우면 상급자에게 보고해 함께 해결하겠습니다. "
                                              f"[비슷한 상황을 겪었던 경험 — 예: '{ex_titles[0]}']에서도 이렇게 대응한 적이 있습니다.")})
        tips_map = {
            "개별 면접": ["답변은 결론부터 30초 안에, 이후 근거 경험으로", "꼬리 질문까지 대비해 경험마다 숫자·결과를 정리"],
            "PT 면접": ["문제 정의를 명확히 해야 해결 방안이 설득력 있음", "슬라이드보다 논리 흐름이 중요",
                       "질의응답에서 한계를 인정하고 보완책을 말하면 좋은 평가"],
            "토론 면접": ["이기는 것보다 합의를 이끄는 태도를 평가", "발언 횟수보다 질과 경청",
                       "다른 사람 이름을 부르며 의견을 연결하면 협업 역량이 드러남"],
            "상황 면접": ["정답보다 판단 기준과 절차를 보여 주기", "혼자 해결하려 하기보다 보고·협의 단계를 포함"],
        }
        if public:
            tips_map["개별 면접"].append("블라인드 채용: 학교명·출신 지역·가족 정보를 말하지 마세요")
        return {"questions": qs, "pt_topics": pt, "discussion_topics": disc, "situation_cases": sit,
                "format_tips": [{"format": f, "tips": tips_map[f]} for f in formats],
                "general_tips": ["[데모 모드] 예상 답변은 경험 기록 문장을 조합한 초안입니다. API 키를 설정하면 자연스러운 문장으로 생성됩니다.",
                                 "[대괄호] 부분은 기록에 없는 정보입니다. 실제 내용으로 채워서 연습하세요.",
                                 "예상 답변을 그대로 외우기보다 단계별 핵심만 기억하고 자기 말로 말해 보세요."]}
