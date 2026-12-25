
import pytest

import providers.provider_manager as provider_manager


class FakeRateLimitError(Exception):
    status_code = 429


class FakeServerError(Exception):
    status_code = 500


def test_groq_success_does_not_call_gemini(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            return "Groq response"

    class FakeGemini:
        def __init__(self, key_number):
            raise AssertionError("Gemini should not be called")

    monkeypatch.setattr(provider_manager, "GroqProvider", FakeGroq)
    monkeypatch.setattr(provider_manager, "GeminiProvider", FakeGemini)

    manager = provider_manager.ProviderManager()

    response = manager.generate_text("Test prompt")

    assert response == "Groq response"
    assert manager.last_request_info["provider"] == "Groq"
    assert manager.last_request_info["key_number"] == 1
    assert len(manager.last_request_info["attempts"]) == 0


def test_gemini_fallback_when_both_groq_accounts_are_rate_limited(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            raise FakeRateLimitError("Rate limit reached")

    class FakeGemini:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            return "Gemini response"

    monkeypatch.setattr(provider_manager, "GroqProvider", FakeGroq)
    monkeypatch.setattr(provider_manager, "GeminiProvider", FakeGemini)

    manager = provider_manager.ProviderManager()

    response = manager.generate_text("Test prompt")

    assert response == "Gemini response"
    assert manager.last_request_info["provider"] == "Gemini"
    assert manager.last_request_info["key_number"] == 1
    assert len(manager.last_request_info["attempts"]) == 2

    assert manager.last_request_info["attempts"][0]["provider"] == "Groq"
    assert manager.last_request_info["attempts"][0]["key_number"] == 1

    assert manager.last_request_info["attempts"][1]["provider"] == "Groq"
    assert manager.last_request_info["attempts"][1]["key_number"] == 2


def test_second_gemini_key_is_used_when_first_fails(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            raise FakeRateLimitError("Rate limit reached")

    class FakeGemini:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            if self.key_number == 1:
                raise FakeServerError("Server unavailable")

            return "Gemini Key 2 response"

    monkeypatch.setattr(provider_manager, "GroqProvider", FakeGroq)
    monkeypatch.setattr(provider_manager, "GeminiProvider", FakeGemini)

    manager = provider_manager.ProviderManager()

    response = manager.generate_text("Test prompt")

    assert response == "Gemini Key 2 response"
    assert manager.last_request_info["provider"] == "Gemini"
    assert manager.last_request_info["key_number"] == 2
    assert len(manager.last_request_info["attempts"]) == 3


def test_unknown_error_does_not_trigger_fallback(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            pass

        def generate_text(self, prompt):
            raise ValueError("Invalid request")

    class FakeGemini:
        def __init__(self, key_number):
            raise AssertionError("Fallback should not happen")

    monkeypatch.setattr(provider_manager, "GroqProvider", FakeGroq)
    monkeypatch.setattr(provider_manager, "GeminiProvider", FakeGemini)

    manager = provider_manager.ProviderManager()

    with pytest.raises(RuntimeError):
        manager.generate_text("Test prompt")

    assert manager.last_request_info["success"] is False
    assert manager.last_request_info["error"] == "other"
    assert len(manager.last_request_info["attempts"]) == 1


@pytest.mark.parametrize(
    "error, expected_category",
    [
        (type("UnauthorizedError", (Exception,), {"status_code": 401})(),
         "authentication"),
        (type("ForbiddenError", (Exception,), {"status_code": 403})(),
         "authentication"),
        (type("RateLimitError", (Exception,), {"status_code": 429})(),
         "rate_limit"),
        (type("InternalServerError", (Exception,), {"status_code": 500})(),
         "server"),
        (TimeoutError("Request timed out"), "network"),
        (ConnectionError("Connection failed"), "network"),
    ],
)
def test_error_classification(error, expected_category):
    assert (
        provider_manager.ProviderManager._classify_error(error)
        == expected_category
    )


def test_wrapped_error_is_classified_using_original_exception():
    original_error = FakeRateLimitError("Rate limit reached")

    try:
        raise original_error
    except FakeRateLimitError as error:
        try:
            raise RuntimeError("Provider request failed") from error
        except RuntimeError as wrapped_error:
            result = provider_manager.ProviderManager._classify_error(
                wrapped_error
            )

    assert result == "rate_limit"


def test_all_providers_failing_raises_error(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            raise FakeRateLimitError("Rate limit reached")

    class FakeGemini:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            raise FakeRateLimitError("Rate limit reached")

    monkeypatch.setattr(provider_manager, "GroqProvider", FakeGroq)
    monkeypatch.setattr(provider_manager, "GeminiProvider", FakeGemini)

    manager = provider_manager.ProviderManager()

    with pytest.raises(RuntimeError, match="All configured AI providers failed"):
        manager.generate_text("Test prompt")

    assert manager.last_request_info["success"] is False
    assert manager.last_request_info["error"] == "all_providers_failed"
    assert len(manager.last_request_info["attempts"]) == 4


def test_empty_prompt_is_rejected():
    manager = provider_manager.ProviderManager()

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        manager.generate_text("   ")
