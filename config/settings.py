
import os
from pathlib import Path

from dotenv import load_dotenv


# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)


class Settings:
    """Central configuration for InsightAI AI providers."""

    # Gemini
    GEMINI_API_KEY_1 = os.getenv("GEMINI_API_KEY_1")
    GEMINI_API_KEY_2 = os.getenv("GEMINI_API_KEY_2")

    # Groq
    GROQ_API_KEY_1 = os.getenv("GROQ_API_KEY_1")
    GROQ_API_KEY_2 = os.getenv("GROQ_API_KEY_2")

    # OpenRouter (optional)
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

    @classmethod
    def validate(cls):
        """Check configured and missing API credentials."""

        credentials = {
            "Gemini Key 1": cls.GEMINI_API_KEY_1,
            "Gemini Key 2": cls.GEMINI_API_KEY_2,
            "Groq Key 1": cls.GROQ_API_KEY_1,
            "Groq Key 2": cls.GROQ_API_KEY_2,
            "OpenRouter": cls.OPENROUTER_API_KEY,
        }

        configured = [
            name for name, key in credentials.items()
            if key and key.strip()
        ]

        missing = [
            name for name, key in credentials.items()
            if not key or not key.strip()
        ]

        return {
            "valid": bool(cls.GROQ_API_KEY_1 and cls.GEMINI_API_KEY_1),
            "configured": configured,
            "missing": missing,
        }


settings = Settings()
