"""Ollama client that can return any schema, built on Agent 2's client."""

from typing import TypeVar

import requests
from pydantic import BaseModel

from src.analysis.llm_client import LLMError, OllamaClient

T = TypeVar("T", bound=BaseModel)


class InsightsLLM(OllamaClient):
    """Same model and settings as Agent 2, but with a schema per request."""

    def generate_as(self, schema: type[T], system: str, prompt: str) -> T:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "format": schema.model_json_schema(),
            # num_predict stops a small model from repeating itself forever.
            "options": {
                "temperature": 0,
                "num_ctx": self.num_ctx,
                "num_predict": 2048,
            },
        }
        last_error = None

        for attempt in range(self.max_retries + 1):
            # At temperature 0 a retry would only repeat the same bad reply.
            payload["options"]["temperature"] = 0.3 * attempt
            try:
                response = self.session.post(
                    f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
                )
                response.raise_for_status()
                content = response.json()["message"]["content"]
                start, end = content.find("{"), content.rfind("}")
                return schema.model_validate_json(content[start:end + 1])
            except requests.ConnectionError as error:
                raise LLMError(
                    f"Cannot reach Ollama at {self.base_url}. Is it running?"
                ) from error
            # Pydantic's ValidationError is a ValueError.
            except (requests.RequestException, KeyError, ValueError) as error:
                last_error = error

        raise LLMError(f"Model '{self.model}' failed: {last_error}")
