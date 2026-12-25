
from providers.groq_provider import GroqProvider


def main():
    print("Testing Groq Key 2...")

    try:
        provider = GroqProvider(key_number=2)

        response = provider.generate_text(
            "Explain data analysis in exactly two sentences."
        )

        print("\nResponse:")
        print(response)
        print("\nGroq Key 2 successful!")

    except Exception as error:
        print("\nGroq Key 2 failed.")
        print("Error type:", type(error).__name__)
        print("Error:", error)


if __name__ == "__main__":
    main()
