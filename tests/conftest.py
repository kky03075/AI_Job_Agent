"""공통 테스트 설정: 프로젝트 루트를 import 경로에 추가하고 샘플 데이터를 제공."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import AnalysisContext  # noqa: E402
from schemas import Experience, PostingInput, Profile, Skills  # noqa: E402


@pytest.fixture
def sample():
    data = json.loads((ROOT / "sample_data" / "sample_experiences.json").read_text(encoding="utf-8"))
    exps = [Experience(id=i, **e) for i, e in enumerate(data["experiences"], 1)]
    posting = PostingInput(company="한빛데이터", job_title="백엔드 개발자",
                           body=(ROOT / "sample_data" / "sample_posting.txt").read_text(encoding="utf-8"))
    return AnalysisContext(profile=Profile(**data["profile"]), posting=posting, experiences=exps,
                           skills=Skills(**data["skills"]), n_questions=9)


class ScriptedClient:
    """실제 LLM 대신 미리 준비한 JSON을 돌려주고, 받은 프롬프트를 기록하는 테스트용 클라이언트."""
    is_mock = True

    def __init__(self, responses: dict[str, list[str]]):
        self.responses = {k: list(v) for k, v in responses.items()}
        self.calls: list[dict] = []

    def complete(self, system, user, *, task, context):
        self.calls.append({"task": task, "system": system, "user": user})
        return self.responses[task].pop(0)
