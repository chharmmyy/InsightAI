
from groq import Groq

from config.settings import settings


class GroqProvider:
    """Handles text generation through Groq."""

    def __init__(self, key_number=1, model="openai/gpt-oss-120b"):
        self.model = model

        # Select the requested Groq API key
        if key_number == 1:
            api_key = settings.GROQ_API_KEY_1
        elif key_number == 2:
            api_key = settings.GROQ_API_KEY_2
        else:
            raise ValueError("key_number must be 1 or 2.")

        if not api_key:
            raise ValueError(
                f"Groq API key {key_number} is not configured."
            )

        self.key_number = key_number
        self.client = Groq(api_key=api_key)

    def generate_text(self, prompt: str) -> str:
        """Generate a text response using Groq."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        completion = self.client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model=self.model,
            max_completion_tokens=512,
        )

        response = completion.choices[0].message.content

        if not response:
            raise RuntimeError("Groq returned an empty response.")

        return response.strip()
