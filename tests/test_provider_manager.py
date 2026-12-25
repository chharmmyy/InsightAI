
import pytest

from providers import provider_manager


class RateLimitError(Exception):
    status_code = 429


class ServerError(Exception):
    status_code = 503


def test_groq_success_does_not_call_gemini(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            return "Groq response"

    class FakeGemini:
        def __init__(self, key_number):
            pytest.fail("Gemini should not be called")

    monkeypatch.setattr(
        provider_manager, "GroqProvider", FakeGroq
    )
    monkeypatch.setattr(
        provider_manager, "GeminiProvider", FakeGemini
    )

    manager = provider_manager.ProviderManager()

    response = manager.generate_text("Test prompt")

    assert response == "Groq response"
    assert manager.last_request_info["provider"] == "Groq"


def test_gemini_fallback_when_groq_is_rate_limited(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            pass

        def generate_text(self, prompt):
            raise RateLimitError("Rate limit reached")

    class FakeGemini:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            return "Gemini response"

    monkeypatch.setattr(
        provider_manager, "GroqProvider", FakeGroq
    )
    monkeypatch.setattr(
        provider_manager, "GeminiProvider", FakeGemini
    )

    manager = provider_manager.ProviderManager()

    response = manager.generate_text("Test prompt")

    assert response == "Gemini response"
    assert manager.last_request_info["provider"] == "Gemini"
    assert manager.last_request_info["key_number"] == 1
    assert len(manager.last_request_info["attempts"]) == 1


def test_second_gemini_key_is_used_when_first_fails(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            pass

        def generate_text(self, prompt):
            raise RateLimitError("Rate limit reached")

    class FakeGemini:
        def __init__(self, key_number):
            self.key_number = key_number

        def generate_text(self, prompt):
            if self.key_number == 1:
                raise ServerError("Server unavailable")

            return "Gemini Key 2 response"

    monkeypatch.setattr(
        provider_manager, "GroqProvider", FakeGroq
    )
    monkeypatch.setattr(
        provider_manager, "GeminiProvider", FakeGemini
    )

    manager = provider_manager.ProviderManager()

    response = manager.generate_text("Test prompt")

    assert response == "Gemini Key 2 response"
    assert manager.last_request_info["provider"] == "Gemini"
    assert manager.last_request_info["key_number"] == 2
    assert len(manager.last_request_info["attempts"]) == 2


def test_unknown_error_does_not_trigger_fallback(monkeypatch):

    class FakeGroq:
        def __init__(self, key_number):
            pass

        def generate_text(self, prompt):
            raise ValueError("Invalid request")

    class FakeGemini:
        def __init__(self, key_number):
            pytest.fail("Gemini should not be called")

    monkeypatch.setattr(
        provider_manager, "GroqProvider", FakeGroq
    )
    monkeypatch.setattr(
        provider_manager, "GeminiProvider", FakeGemini
    )

    manager = provider_manager.ProviderManager()

    with pytest.raises(RuntimeError):
        manager.generate_text("Test prompt")

    assert manager.last_request_info["success"] is False
