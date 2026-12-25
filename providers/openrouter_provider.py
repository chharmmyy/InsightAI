
from openrouter import OpenRouter

from config.settings import settings


class OpenRouterProvider:
    """Handles text generation through OpenRouter."""

    def __init__(self, model="openai/gpt-oss-120b"):
        if not settings.OPENROUTER_API_KEY:
            raise ValueError("OpenRouter API key is not configured.")

        self.client = OpenRouter(
            api_key=settings.OPENROUTER_API_KEY
        )

        self.model = model

    def generate_text(self, prompt: str) -> str:
        """Generate a text response using OpenRouter."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.chat.send(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            stream=False
        )

        choices = getattr(response, "choices", None)

        if not choices:
            raise RuntimeError("OpenRouter returned no choices.")

        content = choices[0].message.content

        if not content:
            raise RuntimeError("OpenRouter returned an empty response.")

        return content.strip()
