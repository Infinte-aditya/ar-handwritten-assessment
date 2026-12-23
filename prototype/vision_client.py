"""Provider-agnostic vision model client for hosted multimodal grading."""

from __future__ import annotations

import abc
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib import request, error

# Configure logging
logger = logging.getLogger("vision_client")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------

@dataclass
class VisionResult:
    """Result of grading a single question."""
    question_id: str
    mark: float
    max_mark: float
    confidence: float
    rationale: str


@dataclass
class VisionResponse:
    """Full response from a vision provider."""
    results: list[VisionResult]
    tokens_used: int
    cost_usd: float
    latency_ms: int
    request_id: str


@dataclass
class QuestionSpec:
    """Question specification for the vision model."""
    id: str
    prompt: str
    marks: float
    scheme: str
    answer_key: Any  # scheme-specific answer key data


# --------------------------------------------------------------------------
# Base provider
# --------------------------------------------------------------------------

class VisionProvider(abc.ABC):
    """Abstract base class for vision model providers."""

    def __init__(self, api_key: str, model: str, timeout: float = 60.0):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._total_tokens = 0
        self._total_cost = 0.0
        self._call_count = 0

    @abc.abstractmethod
    def _build_payload(self, questions: list[QuestionSpec], images: dict[str, str] | None) -> dict:
        """Build the request payload for this provider."""

    @abc.abstractmethod
    def _parse_response(self, data: dict, questions: list[QuestionSpec]) -> VisionResponse:
        """Parse provider response into VisionResponse."""

    def _make_request(self, payload: dict) -> dict:
        """Make HTTP request to provider API."""
        raise NotImplementedError

    def grade(
        self,
        questions: list[QuestionSpec],
        images: dict[str, str] | None = None,
    ) -> VisionResponse:
        """Grade answers using the vision model."""
        request_id = str(uuid.uuid4())[:8]
        start = time.perf_counter()

        payload = self._build_payload(questions, images)

        # Log request (redacted)
        logger.info(f"[{request_id}] Calling {self.__class__.__name__} model={self.model} questions={len(questions)}")

        try:
            response = self._make_request(payload)
        except error.HTTPError as e:
            body = e.read().decode() if e.fp else "no body"
            logger.error(f"[{request_id}] HTTP {e.code}: {body[:500]}")
            raise
        except error.URLError as e:
            logger.error(f"[{request_id}] Network error: {e}")
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Unexpected error: {e}")
            raise

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        vision_response = self._parse_response(response, questions)
        vision_response.latency_ms = elapsed_ms
        vision_response.request_id = request_id

        self._total_tokens += vision_response.tokens_used
        self._total_cost += vision_response.cost_usd
        self._call_count += 1

        logger.info(f"[{request_id}] Completed in {elapsed_ms}ms tokens={vision_response.tokens_used} cost=${vision_response.cost_usd:.6f}")
        return vision_response

    def get_stats(self) -> dict:
        """Return usage statistics."""
        return {
            "provider": self.__class__.__name__,
            "model": self.model,
            "calls": self._call_count,
            "total_tokens": self._total_tokens,
            "total_cost_usd": round(self._total_cost, 6),
        }


# --------------------------------------------------------------------------
# OpenRouter provider (supports many models via OpenAI-compatible API)
# --------------------------------------------------------------------------

class OpenRouterProvider(VisionProvider):
    """OpenRouter provider - supports many vision models via unified API."""

    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    # Rough pricing per 1M tokens (input, output) - update as needed
    PRICING = {
        "openai/gpt-4o": (5.00, 15.00),
        "openai/gpt-4o-mini": (0.15, 0.60),
        "anthropic/claude-3.5-sonnet": (3.00, 15.00),
        "anthropic/claude-3-haiku": (0.25, 1.25),
        "google/gemini-2.0-flash": (0.10, 0.40),
        "google/gemini-1.5-pro": (1.25, 5.00),
    }

    def _get_pricing(self) -> tuple[float, float]:
        return self.PRICING.get(self.model, (1.00, 3.00))  # default estimate

    def _build_payload(self, questions: list[QuestionSpec], images: dict[str, str] | None) -> dict:
        # Build system prompt with answer key
        system = self._build_system_prompt(questions)

        # User message with images (if provided) or just text
        if images:
            content = []
            for q in questions:
                img_b64 = images.get(q.id)
                if img_b64:
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}})
                content.append({"type": "text", "text": f"Question {q.id}: {q.prompt}"})
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ]
        else:
            # Text-only grading (for testing or pre-extracted text)
            user_text = "\n\n".join(f"Question {q.id}: {q.prompt}\nStudent answer: [SEE IMAGE]" for q in questions)
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ]

        return {
            "model": self.model,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
            "max_tokens": 4000,
        }

    def _build_system_prompt(self, questions: list[QuestionSpec]) -> str:
        lines = [
            "You are an expert exam grader. Grade each question based on the answer key provided.",
            "Return ONLY a JSON object with this exact structure:",
            '{"results": [{"question_id": "Q1", "mark": 2.0, "max_mark": 2.0, "confidence": 0.95, "rationale": "..."}, ...]}',
            "",
            "Answer key:",
        ]
        for q in questions:
            lines.append(f"  {q.id} ({q.marks} marks, {q.scheme}):")
            if q.scheme == "exact":
                ans = q.answer_key.get("answer")
                accept = q.answer_key.get("accept", [])
                lines.append(f"    Correct answer: {ans}")
                if accept:
                    lines.append(f"    Also accept: {', '.join(accept)}")
            elif q.scheme == "numeric":
                lines.append(f"    Correct value: {q.answer_key.get('answer')} ± {q.answer_key.get('tolerance', 0)}")
            elif q.scheme == "choice":
                lines.append(f"    Correct option: {q.answer_key.get('answer')}")
                accept = q.answer_key.get("accept", [])
                if accept:
                    lines.append(f"    Also accept: {', '.join(accept)}")
            elif q.scheme == "keywords":
                for kp in q.answer_key.get("key_points", []):
                    lines.append(f"    - {kp['point']} ({kp['marks']} marks): keywords={kp['keywords']}")
        lines.append("")
        lines.append("Grade each question. Output mark (number), confidence (0-1), and brief rationale.")
        return "\n".join(lines)

    def _make_request(self, payload: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/Infinte-aditya/ar-handwritten-assessment",
            "X-Title": "AR Handwritten Assessment",
        }
        data = json.dumps(payload).encode()
        req = request.Request(self.BASE_URL, data=data, headers=headers, method="POST")
        with request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def _parse_response(self, data: dict, questions: list[QuestionSpec]) -> VisionResponse:
        # Extract usage
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

        # Calculate cost
        input_price, output_price = self._get_pricing()
        cost = (prompt_tokens / 1_000_000) * input_price + (completion_tokens / 1_000_000) * output_price

        # Parse content
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON response, using fallback")
            parsed = {"results": []}

        results = []
        for item in parsed.get("results", []):
            results.append(VisionResult(
                question_id=item.get("question_id", ""),
                mark=float(item.get("mark", 0)),
                max_mark=float(item.get("max_mark", 0)),
                confidence=float(item.get("confidence", 0.5)),
                rationale=str(item.get("rationale", "")),
            ))

        return VisionResponse(
            results=results,
            tokens_used=total_tokens,
            cost_usd=cost,
            latency_ms=0,  # set by caller
            request_id="",
        )


# --------------------------------------------------------------------------
# OpenAI provider (direct)
# --------------------------------------------------------------------------

class OpenAIProvider(OpenRouterProvider):
    """OpenAI direct API provider."""

    BASE_URL = "https://api.openai.com/v1/chat/completions"

    PRICING = {
        "gpt-4o": (5.00, 15.00),
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4-turbo": (10.00, 30.00),
    }


# --------------------------------------------------------------------------
# Anthropic provider
# --------------------------------------------------------------------------

class AnthropicProvider(VisionProvider):
    """Anthropic Claude provider."""

    BASE_URL = "https://api.anthropic.com/v1/messages"

    PRICING = {
        "claude-3-5-sonnet-20241022": (3.00, 15.00),
        "claude-3-haiku-20240307": (0.25, 1.25),
        "claude-3-opus-20240229": (15.00, 75.00),
    }

    def _get_pricing(self) -> tuple[float, float]:
        return self.PRICING.get(self.model, (3.00, 15.00))

    def _build_payload(self, questions: list[QuestionSpec], images: dict[str, str] | None) -> dict:
        system = self._build_system_prompt(questions)

        if images:
            content = []
            for q in questions:
                img_b64 = images.get(q.id)
                if img_b64:
                    content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}})
                content.append({"type": "text", "text": f"Question {q.id}: {q.prompt}"})
            messages = [{"role": "user", "content": content}]
        else:
            user_text = "\n\n".join(f"Question {q.id}: {q.prompt}\nStudent answer: [SEE IMAGE]" for q in questions)
            messages = [{"role": "user", "content": user_text}]

        return {
            "model": self.model,
            "system": system,
            "messages": messages,
            "max_tokens": 4000,
            "temperature": 0.1,
        }

    def _build_system_prompt(self, questions: list[QuestionSpec]) -> str:
        lines = [
            "You are an expert exam grader. Grade each question based on the answer key provided.",
            "Return ONLY a JSON object with this exact structure:",
            '{"results": [{"question_id": "Q1", "mark": 2.0, "max_mark": 2.0, "confidence": 0.95, "rationale": "..."}, ...]}',
            "",
            "Answer key:",
        ]
        for q in questions:
            lines.append(f"  {q.id} ({q.marks} marks, {q.scheme}):")
            if q.scheme == "exact":
                ans = q.answer_key.get("answer")
                accept = q.answer_key.get("accept", [])
                lines.append(f"    Correct answer: {ans}")
                if accept:
                    lines.append(f"    Also accept: {', '.join(accept)}")
            elif q.scheme == "numeric":
                lines.append(f"    Correct value: {q.answer_key.get('answer')} ± {q.answer_key.get('tolerance', 0)}")
            elif q.scheme == "choice":
                lines.append(f"    Correct option: {q.answer_key.get('answer')}")
                accept = q.answer_key.get("accept", [])
                if accept:
                    lines.append(f"    Also accept: {', '.join(accept)}")
            elif q.scheme == "keywords":
                for kp in q.answer_key.get("key_points", []):
                    lines.append(f"    - {kp['point']} ({kp['marks']} marks): keywords={kp['keywords']}")
        lines.append("")
        lines.append("Grade each question. Output mark (number), confidence (0-1), and brief rationale.")
        return "\n".join(lines)

    def _make_request(self, payload: dict) -> dict:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        data = json.dumps(payload).encode()
        req = request.Request(self.BASE_URL, data=data, headers=headers, method="POST")
        with request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def _parse_response(self, data: dict, questions: list[QuestionSpec]) -> VisionResponse:
        usage = data.get("usage", {})
        prompt_tokens = usage.get("input_tokens", 0)
        completion_tokens = usage.get("output_tokens", 0)
        total_tokens = prompt_tokens + completion_tokens

        input_price, output_price = self._get_pricing()
        cost = (prompt_tokens / 1_000_000) * input_price + (completion_tokens / 1_000_000) * output_price

        content = data.get("content", [{}])[0].get("text", "{}")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON response, using fallback")
            parsed = {"results": []}

        results = []
        for item in parsed.get("results", []):
            results.append(VisionResult(
                question_id=item.get("question_id", ""),
                mark=float(item.get("mark", 0)),
                max_mark=float(item.get("max_mark", 0)),
                confidence=float(item.get("confidence", 0.5)),
                rationale=str(item.get("rationale", "")),
            ))

        return VisionResponse(
            results=results,
            tokens_used=total_tokens,
            cost_usd=cost,
            latency_ms=0,
            request_id="",
        )


# --------------------------------------------------------------------------
# Factory and configuration
# --------------------------------------------------------------------------

PROVIDERS = {
    "openrouter": OpenRouterProvider,
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
}


def create_provider(
    provider_name: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 60.0,
) -> VisionProvider:
    """Create a vision provider from environment or arguments."""
    provider_name = (provider_name or os.getenv("VISION_PROVIDER", "openrouter")).lower()
    api_key = api_key or os.getenv("VISION_API_KEY")
    model = model or os.getenv("VISION_MODEL")

    if not api_key:
        raise ValueError("VISION_API_KEY environment variable not set")

    if provider_name not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider_name}. Options: {', '.join(PROVIDERS)}")

    # Default models per provider
    if not model:
        defaults = {
            "openrouter": "openai/gpt-4o-mini",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-haiku-20240307",
        }
        model = defaults.get(provider_name, "openai/gpt-4o-mini")

    provider_class = PROVIDERS[provider_name]
    return provider_class(api_key=api_key, model=model, timeout=timeout)


# --------------------------------------------------------------------------
# Integration with marker.py question format
# --------------------------------------------------------------------------

def questions_to_specs(questions: list[dict]) -> list[QuestionSpec]:
    """Convert marker.py question format to QuestionSpec."""
    specs = []
    for q in questions:
        answer_key = {}
        if q["scheme"] == "exact":
            answer_key = {"answer": q.get("answer"), "accept": q.get("accept", [])}
        elif q["scheme"] == "numeric":
            answer_key = {"answer": q.get("answer"), "tolerance": q.get("tolerance", 0)}
        elif q["scheme"] == "choice":
            answer_key = {"answer": q.get("answer"), "accept": q.get("accept", [])}
        elif q["scheme"] == "keywords":
            answer_key = {"key_points": q.get("key_points", [])}

        specs.append(QuestionSpec(
            id=q["id"],
            prompt=q.get("prompt", ""),
            marks=float(q["marks"]),
            scheme=q["scheme"],
            answer_key=answer_key,
        ))
    return specs


# --------------------------------------------------------------------------
# CLI test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Quick test with mock
    print("Vision client module loaded.")
    print(f"Available providers: {list(PROVIDERS.keys())}")

    # Test QuestionSpec conversion
    test_questions = [{
        "id": "Q1", "prompt": "What is 2+2?", "marks": 2, "scheme": "exact",
        "answer": "4", "accept": ["four"]
    }]
    specs = questions_to_specs(test_questions)
    print(f"Test spec: {specs[0].id} marks={specs[0].marks} scheme={specs[0].scheme}")
    print("OK")