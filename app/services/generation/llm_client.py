"""
LLM client supporting OpenAI-compatible APIs (OpenAI, NVIDIA NIM, Ollama).

All providers expose the same OpenAI Chat Completions interface, so we use
the openai SDK with a configurable base_url to switch providers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

_SYSTEM_PROMPT_TEMPLATE = """You are an expert assistant that answers questions based exclusively on the provided context documents.

Rules:
1. Answer ONLY using information from the provided context.
2. If the context does not contain enough information to answer the question, say so clearly.
3. Always cite the source document(s) you used (filename and page number if available).
4. Be concise, accurate, and professional.
5. Do not hallucinate or invent information not present in the context.
6. Format your answer in clear, structured prose.

Context:
{context}
"""


@dataclass
class LLMResponse:
    """Structured response from the LLM."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    finish_reason: str


class LLMClient:
    """
    Unified LLM client for OpenAI, NVIDIA NIM, and Ollama.

    Provider selection is controlled by the LLM_PROVIDER env variable.
    All providers expose an OpenAI-compatible Chat Completions endpoint.
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> None:
        self.provider = provider or settings.llm_provider
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self.temperature = temperature if temperature is not None else settings.llm_temperature

        if self.provider == "openai":
            self.model = model or settings.openai_model
            self.api_key = api_key or settings.openai_api_key
            self.api_base = api_base or settings.openai_api_base
        elif self.provider == "nvidia":
            self.model = model or settings.nvidia_model
            self.api_key = api_key or settings.nvidia_api_key
            self.api_base = api_base or settings.nvidia_api_base
        elif self.provider == "ollama":
            self.model = model or "llama3"
            self.api_key = api_key or "ollama"
            self.api_base = api_base or "http://localhost:11434/v1"
        else:
            raise ValueError(f"Unknown LLM provider: '{self.provider}'")

        self._client = None  # lazy-loaded

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
            )
            logger.info(
                "LLM client initialised",
                provider=self.provider,
                model=self.model,
                base_url=self.api_base,
            )
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def generate(
        self,
        question: str,
        context: str,
        conversation_history: list[dict] | None = None,
        system_prompt: str | None = None,
    ) -> LLMResponse:
        """
        Generate an answer grounded in the provided context.

        Parameters
        ----------
        question             : user's question
        context              : retrieved and formatted context passages
        conversation_history : optional list of prior {role, content} turns
        system_prompt        : override default system prompt

        Returns
        -------
        LLMResponse with answer, token counts, and latency
        """
        client = self._get_client()

        sys_prompt = system_prompt or _SYSTEM_PROMPT_TEMPLATE.format(context=context)

        messages: list[dict] = [{"role": "system", "content": sys_prompt}]

        if conversation_history:
            messages.extend(conversation_history[-10:])  # last 5 turns

        messages.append({"role": "user", "content": question})

        start = time.perf_counter()
        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=settings.llm_top_p,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000

            usage = response.usage
            content = response.choices[0].message.content or ""
            finish_reason = response.choices[0].finish_reason or "stop"

            llm_resp = LLMResponse(
                content=content,
                model=response.model,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
                latency_ms=round(elapsed_ms, 1),
                finish_reason=finish_reason,
            )

            logger.debug(
                "LLM generation complete",
                provider=self.provider,
                model=self.model,
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
                latency_ms=llm_resp.latency_ms,
            )
            return llm_resp

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error(
                "LLM generation failed",
                provider=self.provider,
                model=self.model,
                error=str(exc),
                elapsed_ms=round(elapsed_ms, 1),
            )
            raise

    def get_client_info(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "api_base": self.api_base,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
