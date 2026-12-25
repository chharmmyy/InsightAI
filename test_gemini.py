
from providers.gemini_provider import GeminiProvider


def main():
    print("Testing Gemini Key 2...")

    try:
        provider = GeminiProvider(key_number=2)

        response = provider.generate_text(
            "Explain data analysis in exactly two sentences."
        )

        print("\nResponse:")
        print(response)
        print("\nGemini Key 2 successful!")

    except Exception as error:
        print("\nGemini Key 2 failed.")
        print("Error type:", type(error).__name__)
        print("Error:", error)


if __name__ == "__main__":
    main()
