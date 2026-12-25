
from google import genai

from config.settings import settings


class GeminiProvider:
    """Handles text generation through Gemini."""

    def __init__(self, key_number=1, model="gemini-3.8-flash"):

        if key_number == 1:
            api_key = settings.GEMINI_API_KEY_1
        elif key_number == 2:
            api_key = settings.GEMINI_API_KEY_2
        else:
            raise ValueError("key_number must be 1 or 2.")

        if not api_key:
            raise ValueError(
                f"Gemini API key {key_number} is not configured."
            )

        self.client = genai.Client(api_key=api_key)
        self.key_number = key_number
        self.model = model

    def generate_text(self, prompt: str) -> str:
        """Generate a text response using Gemini."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )

        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")

        return response.text.strip()
