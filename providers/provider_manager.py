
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
    
    @staticmethod
    def _classify_error(error):
        """
        Classify provider errors using HTTP status codes,
        SDK exception names, and chained exceptions.
        """

        current_error = error
        visited = set()

        while current_error is not None and id(current_error) not in visited:
            visited.add(id(current_error))

            error_name = type(current_error).__name__.lower()

            # Extract status information from different SDKs.
            status_codes = [
                getattr(current_error, "status_code", None),
                getattr(current_error, "code", None),
            ]

            response = getattr(current_error, "response", None)

            if response is not None:
                status_codes.append(
                    getattr(response, "status_code", None)
                )

            # Authentication and permission errors
            if any(code in (401, 403) for code in status_codes):
                return "authentication"

            if any(word in error_name for word in (
                "authentication",
                "unauthorized",
                "unauthenticated",
                "permissiondenied",
                "forbidden",
            )):
                return "authentication"

            # Rate-limit and quota errors
            if any(code == 429 for code in status_codes):
                return "rate_limit"

            if any(word in error_name for word in (
                "ratelimit",
                "toomanyrequests",
                "resourceexhausted",
                "quotaexceeded",
            )):
                return "rate_limit"

            # Server errors
            if any(
                isinstance(code, int) and code >= 500
                for code in status_codes
            ):
                return "server"

            if any(word in error_name for word in (
                "servererror",
                "internalserver",
                "serviceunavailable",
                "badgateway",
            )):
                return "server"

            # Network and timeout errors
            if isinstance(current_error, (ConnectionError, TimeoutError)):
                return "network"

            if any(word in error_name for word in (
                "connection",
                "timeout",
                "network",
                "transport",
                "protocol",
                "connecterror",
                "readerror",
                "writeerror",
                "pooltimeout",
            )):
                return "network"

            # Inspect the underlying exception if this error was wrapped.
            current_error = (
                current_error.__cause__
                or current_error.__context__
            )

        # Unknown errors are treated as non-retryable.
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
