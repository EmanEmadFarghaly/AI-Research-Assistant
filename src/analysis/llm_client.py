"""Minimal client for a local open-source model served by Ollama."""

import os

import requests
from dotenv import load_dotenv
from pydantic import ValidationError

from src.analysis.schemas import PaperAnalysis

load_dotenv()


class LLMError(RuntimeError):
    """Raised when the model cannot be reached or returns unusable output."""


class OllamaClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        num_ctx: int = 8192,
        timeout: int = 600,
        max_retries: int = 2,
    ):
        self.model = model or os.getenv("OLLAMA_MODEL") or "qwen3.5:4b"
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
        ).rstrip("/")
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()

    def generate(self, system: str, prompt: str) -> PaperAnalysis:
        """Ask for JSON matching PaperAnalysis, retrying on invalid output."""

        schema = PaperAnalysis.model_json_schema()
        schema["required"] = list(schema["properties"])
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "format": schema,
            # Without num_ctx, long prompts can be silently truncated.
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
        }
        last_error = None

        for _ in range(self.max_retries + 1):
            try:
                response = self.session.post(
                    f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
                )
                response.raise_for_status()
                content = response.json()["message"]["content"]
                return self.parse(content)
            except requests.ConnectionError as error:
                raise LLMError(
                    f"Cannot reach Ollama at {self.base_url}. Is it running?"
                ) from error
            except (requests.RequestException, KeyError, ValueError) as error:
                last_error = error

        raise LLMError(f"Model '{self.model}' failed: {last_error}")

    @staticmethod
    def parse(content: str) -> PaperAnalysis:
        """Validate the reply, tolerating text around the JSON object."""

        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end < start:
            raise ValueError("Model reply contains no JSON object.")

        try:
            result = PaperAnalysis.model_validate_json(content[start:end + 1])
        except ValidationError as error:
            raise ValueError(f"Reply does not match the schema: {error}") from error

        missing = set(PaperAnalysis.model_fields) - result.model_fields_set
        if missing:
            raise ValueError(f"Reply is missing fields: {sorted(missing)}")
        if not any(result.model_dump().values()):
            raise ValueError("Model returned an empty analysis.")
        return result
