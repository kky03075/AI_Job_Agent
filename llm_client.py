"""LLM API 호출 계층.

- LLMClient: 모든 클라이언트가 지켜야 하는 최소 인터페이스(complete 메서드 하나).
  → 모델/제공자를 바꿀 때 이 파일만 수정하면 됩니다.
- OpenAIClient: OpenAI 또는 OpenAI 호환 API(base_url 지정) 호출.
- call_structured(): JSON 추출 → Pydantic 검증 → 실패 시 오류 내용을 알려 주고 재요청.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """사용자에게 보여 줄 수 있는(=API 키가 포함되지 않은) 오류 메시지."""


class LLMClient(Protocol):
    is_mock: bool

    def complete(self, system: str, user: str, *, task: str, context: dict[str, Any]) -> str:
        """system/user 프롬프트를 보내고 모델의 원문 응답(JSON 문자열 기대)을 돌려준다.
        task/context는 모의(Mock) 클라이언트만 사용하며 실제 API에는 전송되지 않는다."""
        ...


class OpenAIClient:
    is_mock = False

    def __init__(self, api_key: str, model: str, base_url: str | None = None,
                 temperature: float | None = 0.2, json_mode: bool = True,
                 timeout: float = 90, network_retries: int = 2):
        if not api_key:
            raise LLMError("API 키가 설정되지 않았습니다. .env 파일의 OPENAI_API_KEY를 확인하세요.")
        from openai import OpenAI  # 지연 import: 테스트 시 openai 없이도 다른 모듈 사용 가능

        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.model = model
        self.temperature = temperature
        self.json_mode = json_mode
        self.network_retries = network_retries

    def complete(self, system: str, user: str, *, task: str = "", context: dict | None = None) -> str:
        import openai

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self.network_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                if not content.strip():
                    raise LLMError("모델이 빈 응답을 반환했습니다.")
                return content
            except openai.AuthenticationError as e:
                raise LLMError("API 키 인증에 실패했습니다. 키가 올바른지 확인하세요.") from e
            except openai.NotFoundError as e:
                raise LLMError(f"모델 '{self.model}'을(를) 찾을 수 없습니다. .env의 LLM_MODEL을 확인하세요.") from e
            except openai.BadRequestError as e:
                msg = str(e).lower()
                # 일부 모델/호환 API는 temperature나 json 모드를 지원하지 않음 → 해당 옵션을 빼고 재시도
                if "temperature" in msg and "temperature" in kwargs:
                    kwargs.pop("temperature"); self.temperature = None; continue
                if "response_format" in msg and "response_format" in kwargs:
                    kwargs.pop("response_format"); self.json_mode = False; continue
                raise LLMError(f"요청 형식 오류: {type(e).__name__}") from e
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError) as e:
                last_err = e
                time.sleep(min(2 ** attempt, 8))
            except openai.APIError as e:
                raise LLMError(f"API 오류가 발생했습니다: {type(e).__name__}") from e
        names = {"RateLimitError": "요청 한도 초과(잠시 후 다시 시도하세요)",
                 "APIConnectionError": "네트워크 연결 실패",
                 "APITimeoutError": "응답 시간 초과"}
        reason = names.get(type(last_err).__name__, type(last_err).__name__)
        raise LLMError(f"API 호출에 실패했습니다: {reason}")


# ---------------------------------------------------------------------------
# JSON 파싱 + Pydantic 검증 + 재요청
# ---------------------------------------------------------------------------
def extract_json(text: str) -> Any:
    """모델 응답에서 JSON 객체를 꺼낸다. ```json 코드 블록이나 앞뒤 설명문도 허용."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start:end + 1])


def call_structured(client: LLMClient, system: str, user: str, model_cls: type[T], *,
                    task: str, context: dict | None = None, max_repairs: int = 2) -> T:
    """LLM을 호출하고 결과를 model_cls로 검증해 돌려준다.
    JSON 오류/스키마 불일치 시 오류 내용을 덧붙여 최대 max_repairs번 다시 요청한다."""
    prompt = user
    last_problem = ""
    for _ in range(max_repairs + 1):
        raw = client.complete(system, prompt, task=task, context=context or {})
        try:
            data = extract_json(raw)
            return model_cls.model_validate(data)
        except json.JSONDecodeError as e:
            last_problem = f"JSON 형식 오류: {e.msg} (위치 {e.pos})"
        except ValidationError as e:
            errs = "; ".join(f"{'.'.join(map(str, er['loc']))}: {er['msg']}" for er in e.errors()[:8])
            last_problem = f"스키마 검증 오류: {errs}"
        prompt = (f"{user}\n\n[이전 응답의 문제]\n{last_problem}\n"
                  "위 문제를 고쳐 지정된 JSON 구조만 다시 출력하세요. 설명 문장은 쓰지 마세요.")
    raise LLMError(f"AI 응답을 정해진 구조로 변환하지 못했습니다. ({last_problem})")


def build_client(settings, use_mock: bool = False) -> LLMClient:
    if use_mock:
        from mock_llm import MockLLMClient
        return MockLLMClient()
    return OpenAIClient(api_key=settings.api_key, model=settings.model, base_url=settings.base_url,
                        temperature=settings.temperature, json_mode=settings.json_mode,
                        timeout=settings.timeout, network_retries=settings.max_retries)
