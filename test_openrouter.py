
from providers.openrouter_provider import OpenRouterProvider


def main():
    print("Connecting to OpenRouter...")

    try:
        provider = OpenRouterProvider()

        response = provider.generate_text(
            "Explain what a data analyst does in exactly two sentences."
        )

        print("\nOpenRouter response:")
        print(response)

        print("\nOpenRouter API connection successful!")

    except Exception as error:
        print("\nOpenRouter connection failed.")
        print("Error type:", type(error).__name__)
        print("Error:", error)


if __name__ == "__main__":
    main()
