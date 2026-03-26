from __future__ import annotations

import os
from typing import Any, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from utils import retry

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """
    Production-oriented OpenAI wrapper that:
    - requests JSON outputs
    - validates/parse responses with a Pydantic model
    - retries on transient failures or validation errors
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> None:
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for non-mock mode.")
        self.client = OpenAI(api_key=api_key, timeout=timeout_s)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def chat_json(self, *, system_prompt: str, user_prompt: str, response_model: Type[T]) -> T:
        """
        Returns a validated Pydantic model parsed from a JSON response.
        """

        def _call() -> T:
            print(f"[LLM] Using model: {self.model}")
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                # Ensures valid JSON where supported.
                response_format={"type": "json_object"},
            )
            content = (resp.choices[0].message.content or "").strip()
            return response_model.model_validate_json(content)

        return retry(_call, max_attempts=3)

