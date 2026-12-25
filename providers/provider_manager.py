
import time

from providers.groq_provider import GroqProvider
from providers.gemini_provider import GeminiProvider


class ProviderManager:
    """
    Manages AI providers with automatic fallback.

    Priority:
    1. Groq Account 1
    2. Groq Account 2
    3. Gemini Account 1
    4. Gemini Account 2
    """

    def __init__(self):
        self.last_request_info = {}

    @staticmethod
    def _classify_error(error):
        """Classify provider errors without exposing credentials."""

        status_code = getattr(error, "status_code", None)
        error_name = type(error).__name__.lower()

        if status_code in (401, 403) or any(
            word in error_name
            for word in ("authentication", "permission")
        ):
            return "authentication"

        if status_code == 429 or any(
            word in error_name
            for word in ("ratelimit", "resourceexhausted")
        ):
            return "rate_limit"

        if any(
            word in error_name
            for word in ("connection", "timeout")
        ):
            return "network"

        if (
            isinstance(status_code, int) and status_code >= 500
        ) or any(
            word in error_name
            for word in ("servererror", "internalserver")
        ):
            return "server"

        return "other"

    def generate_text(self, prompt: str) -> str:
        """Generate text using the configured provider fallback order."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        providers = [
            ("Groq", 1, GroqProvider),
            ("Groq", 2, GroqProvider),
            ("Gemini", 1, GeminiProvider),
            ("Gemini", 2, GeminiProvider),
        ]

        attempts = []

        for provider_name, key_number, provider_class in providers:
            start_time = time.perf_counter()

            try:
                provider = provider_class(key_number=key_number)
                response = provider.generate_text(prompt)

                latency = round(
                    time.perf_counter() - start_time, 3
                )

                self.last_request_info = {
                    "success": True,
                    "provider": provider_name,
                    "key_number": key_number,
                    "latency_seconds": latency,
                    "attempts": attempts,
                    "error": None,
                }

                return response

            except Exception as error:
                latency = round(
                    time.perf_counter() - start_time, 3
                )

                error_category = self._classify_error(error)

                attempts.append({
                    "provider": provider_name,
                    "key_number": key_number,
                    "error_category": error_category,
                    "latency_seconds": latency,
                })

                if error_category == "other":
                    self.last_request_info = {
                        "success": False,
                        "attempts": attempts,
                        "error": error_category,
                    }

                    raise RuntimeError(
                        f"{provider_name} request failed. "
                        "Check the request and provider configuration."
                    ) from error

        self.last_request_info = {
            "success": False,
            "attempts": attempts,
            "error": "all_providers_failed",
        }

        raise RuntimeError(
            "All configured AI providers failed. "
            "Check provider availability and API limits."
        )
