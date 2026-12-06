"""환경변수 및 설정 관리.

.env 파일에서 API 키와 모델 설정을 읽어 옵니다.
API 키는 이 모듈 밖으로 화면에 출력하지 않습니다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str
    base_url: str | None      # OpenAI 호환 API(예: 다른 LLM 제공자) 사용 시 지정
    temperature: float | None  # 비워 두면 전달하지 않음(일부 모델은 temperature 미지원)
    json_mode: bool            # response_format=json_object 사용 여부
    timeout: float
    max_retries: int
    db_path: Path

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)


def load_settings() -> Settings:
    temp_raw = _env("LLM_TEMPERATURE", "0.2")
    db_raw = _env("DB_PATH", "data/app.db")
    db_path = Path(db_raw)
    if not db_path.is_absolute():
        db_path = BASE_DIR / db_path
    return Settings(
        api_key=_env("OPENAI_API_KEY"),
        model=_env("LLM_MODEL", "gpt-4o-mini"),
        base_url=_env("OPENAI_BASE_URL") or None,
        temperature=float(temp_raw) if temp_raw else None,
        json_mode=_env("LLM_JSON_MODE", "true").lower() in ("1", "true", "yes"),
        timeout=float(_env("LLM_TIMEOUT", "90")),
        max_retries=int(_env("LLM_MAX_RETRIES", "2")),
        db_path=db_path,
    )


# 화면 선택지 ------------------------------------------------------------
JOB_SUGGESTIONS = [
    "백엔드 개발", "프론트엔드 개발", "데이터 분석", "AI/머신러닝 엔지니어",
    "전기·전자 설계", "임베디드 SW", "기계 설계", "생산·품질 관리",
    "경영기획", "마케팅", "영업", "인사(HR)", "UI/UX 디자인", "시각 디자인",
]
APPLY_TYPES = ["선택 안 함", "신입", "인턴", "경력"]
EXPERIENCE_TYPES = ["프로젝트", "대외활동", "동아리", "인턴 및 직무 경험", "공모전", "교육 및 실습", "기타 활동"]

ANALYSIS_PURPOSES = {
    "전체 취업 준비 분석": ["posting", "matching", "gap", "interview"],
    "채용공고 핵심 역량 분석": ["posting"],
    "직무 관련 경험 추천": ["posting", "matching"],
    "부족한 역량 분석": ["posting", "matching", "gap"],
    "맞춤형 면접 질문 생성": ["posting", "matching", "gap", "interview"],
}

STAGE_LABELS = {
    "posting": "채용공고 분석",
    "matching": "경험 매칭",
    "gap": "역량 비교",
    "interview": "면접 질문 생성",
}

MIN_POSTING_CHARS = 30
