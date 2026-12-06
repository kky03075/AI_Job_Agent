"""서류 전형 가산점 계산 (AI 없이 코드로 계산).

공고에서 추출한 가산점 표(ScreeningCriteria)와 사용자가 입력한 보유 역량(Skills)을 비교해
- 어떤 항목을 이미 충족하는지 자동 판단하고
- 분야별 상한(cap)과 '같은 분야 최고 1개만 인정'(group) 규칙을 적용해 현재 점수를 계산하고
- 아직 충족하지 못한 항목마다 '취득하면 실제로 몇 점이 오르는지'(한계 이득)를 계산합니다.

AI는 공고에서 표를 옮겨 적는 일만 하고, 판정과 계산은 모두 이 모듈이 합니다.
우대 대상 정보(지역인재 등)는 외부 AI로 보내지 않고 여기서만 사용합니다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations

from grounding import fmt_points, normalize_test
from schemas import ScoreRule, ScreeningCriteria, Skills

OPIC_ORDER = ["NL", "NM", "NH", "IL", "IM1", "IM2", "IM3", "IH", "AL"]

_LANG_PATTERNS = [  # (시험, 정규식) — Speaking을 TOEIC보다 먼저 검사
    ("TOEIC Speaking", r"(?:toeic\s*speaking|토익\s*스피킹|토스)\D{0,6}?(\d{2,3})"),
    ("TOEIC", r"(?:toeic|토익)(?!\s*(?:speaking|스피킹))\D{0,6}?(\d{3})"),
    ("TEPS", r"(?:teps|텝스)\D{0,6}?(\d{3})"),
    ("TOEFL", r"(?:toefl|토플)\D{0,8}?(\d{2,3})"),
]


def _norm(text: str) -> str:
    return re.sub(r"[\s·・()\[\]\-_/]+", "", (text or "").lower())


def parse_language(text: str) -> dict[str, object]:
    """'TOEIC 820, OPIc IH' → {'TOEIC': 820.0, 'OPIc': 'IH'}. 같은 시험이 여러 번이면 최고 점수."""
    out: dict[str, object] = {}
    low = (text or "").lower()
    for test, pat in _LANG_PATTERNS:
        for m in re.finditer(pat, low):
            val = float(m.group(1))
            out[test] = max(out.get(test, 0.0), val)
    for m in re.finditer(r"(?:opic|오픽)\s*[:\-]?\s*(al|ih|im3|im2|im1|im|il|nh|nm|nl)\b", low):
        lv = m.group(1).upper()
        lv = "IM1" if lv == "IM" else lv
        if "OPIc" not in out or OPIC_ORDER.index(lv) > OPIC_ORDER.index(out["OPIc"]):
            out["OPIc"] = lv
    return out


def rule_held(rule: ScoreRule, skills: Skills) -> bool | None:
    """True=충족, False=미충족, None=자동 판단 불가(사용자가 직접 체크)."""
    if rule.category == "어학" or rule.test:
        test = normalize_test(rule.test)
        if not test:
            return None
        scores = parse_language(skills.foreign_languages + " " + skills.certificates + " " + skills.others)
        have = scores.get(test)
        if have is None:
            return False
        if test == "OPIc":
            if not rule.min_level or rule.min_level.upper() not in OPIC_ORDER:
                return None
            return OPIC_ORDER.index(str(have)) >= OPIC_ORDER.index(rule.min_level.upper())
        if rule.min_score is None:
            return None
        return float(have) >= rule.min_score
    pool = skills.preferential if rule.category == "우대" else (
        skills.certificates + " " + skills.education_courses + " " + skills.others)
    names = [rule.item] + rule.aliases
    if any(_norm(n) and _norm(n) in _norm(pool) for n in names):
        return True
    if rule.category in ("우대", "기타") and not pool.strip():
        return None
    return False


def auto_held(criteria: ScreeningCriteria, skills: Skills) -> dict[str, bool | None]:
    return {r.id: rule_held(r, skills) for r in criteria.rules if r.verified}


@dataclass
class CategoryScore:
    category: str
    got: float
    max_possible: float
    cap: float | None
    counted: list[str] = field(default_factory=list)   # 실제로 점수에 반영된 rule id


@dataclass
class ScoreReport:
    total: float
    max_total: float
    categories: list[CategoryScore]
    improvements: list[tuple[ScoreRule, float]]          # (미충족 항목, 취득 시 오르는 점수)


def _category_scores(criteria: ScreeningCriteria, held: set[str]) -> list[CategoryScore]:
    caps = {c.category: c.cap for c in criteria.caps}
    rules = [r for r in criteria.rules if r.verified]
    cats: list[str] = list(dict.fromkeys(r.category for r in rules))
    out = []
    for cat in cats:
        in_cat = [r for r in rules if r.category == cat]

        def best_sum(subset):
            groups: dict[str, ScoreRule] = {}
            for r in subset:
                key = r.group or f"__{r.id}"
                if key not in groups or r.points > groups[key].points:
                    groups[key] = r
            return sum(r.points for r in groups.values()), [r.id for r in groups.values()]

        got, counted = best_sum([r for r in in_cat if r.id in held])
        mx, _ = best_sum(in_cat)
        cap = caps.get(cat)
        if cap is not None:
            got, mx = min(got, cap), min(mx, cap)
        out.append(CategoryScore(cat, got, mx, cap, counted))
    return out


def compute(criteria: ScreeningCriteria, held: set[str]) -> ScoreReport:
    cats = _category_scores(criteria, held)
    total = sum(c.got for c in cats)
    improvements = []
    for r in criteria.rules:
        if not r.verified or r.id in held:
            continue
        gain = sum(c.got for c in _category_scores(criteria, held | {r.id})) - total
        if gain > 0:
            improvements.append((r, round(gain, 2)))
    improvements.sort(key=lambda x: -x[1])
    return ScoreReport(total=round(total, 2), max_total=round(sum(c.max_possible for c in cats), 2),
                       categories=cats, improvements=improvements)


def headline(report: ScoreReport) -> tuple[str, str]:
    big = f"현재 서류 가산점 {fmt_points(report.total)}점 / 최대 {fmt_points(report.max_total)}점"
    if not report.improvements:
        return big, "받을 수 있는 가산점을 모두 확보했어요."
    r, gain = report.improvements[0]
    return big, f"'{r.item}'을(를) 갖추면 +{fmt_points(gain)}점으로 가장 크게 오릅니다."


# ---------------------------------------------------------------------------
# 합격선(커트라인) 대비 분석
# ---------------------------------------------------------------------------
@dataclass
class TargetReport:
    cutoff: float
    margin: float
    target: float                     # 안정권 기준 = 합격선 + 여유 점수
    total: float
    status: str                       # 안정권 / 합격선 근접 / 합격선 미달
    need_cutoff: float                # 합격선까지 더 필요한 점수
    need_target: float                # 안정권까지 더 필요한 점수
    paths: list[tuple[list[ScoreRule], float]]   # (취득할 항목들, 달성 후 점수)
    reachable: bool                   # 모든 항목을 갖춰도 안정권에 닿을 수 있는지


def _total(criteria: ScreeningCriteria, held: set[str]) -> float:
    return sum(c.got for c in _category_scores(criteria, held))


def target_analysis(criteria: ScreeningCriteria, held: set[str], cutoff: float, margin: float = 2.0,
                    max_items: int = 3, max_paths: int = 3) -> TargetReport:
    """현재 점수와 합격선을 비교하고, 안정권에 도달하는 가장 짧은 취득 조합을 찾는다."""
    total = _total(criteria, held)
    target = cutoff + margin
    status = "안정권" if total >= target else ("합격선 근접" if total >= cutoff else "합격선 미달")
    # 우대(지역인재 등)는 노력으로 갖출 수 있는 항목이 아니므로 취득 경로에서 제외
    candidates = [r for r in criteria.rules if r.verified and r.id not in held and r.category != "우대"]
    max_total = _total(criteria, held | {r.id for r in candidates})
    paths: list[tuple[list[ScoreRule], float]] = []
    goal = target if max_total >= target else cutoff   # 안정권이 불가능하면 합격선이라도
    if total < target and max_total >= goal:
        for k in range(1, max_items + 1):
            found = []
            for combo in combinations(candidates, k):
                ids = {r.id for r in combo}
                score = _total(criteria, held | ids)
                if score < goal:
                    continue
                # 빼도 점수가 그대로인 항목이 있으면 낭비 조합이므로 제외
                if any(_total(criteria, held | (ids - {r.id})) >= score for r in combo):
                    continue
                found.append((list(combo), round(score, 2)))
            found.sort(key=lambda x: -x[1])
            paths.extend(found)
            if len(paths) >= max_paths:
                break
    return TargetReport(cutoff=cutoff, margin=margin, target=target, total=round(total, 2), status=status,
                        need_cutoff=round(max(0.0, cutoff - total), 2), need_target=round(max(0.0, target - total), 2),
                        paths=paths[:max_paths], reachable=max_total >= target)
