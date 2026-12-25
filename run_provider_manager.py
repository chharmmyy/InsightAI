
from providers.provider_manager import ProviderManager


def main():
    print("Testing InsightAI Provider Manager...")

    manager = ProviderManager()

    try:
        response = manager.generate_text(
            "Explain data analysis in exactly two sentences."
        )

        print("\nGenerated Response:")
        print(response)

        print("\nRequest Information:")
        print(manager.last_request_info)

        print("\nProvider Manager test successful!")

    except Exception as error:
        print("\nProvider Manager test failed.")
        print("Error type:", type(error).__name__)
        print("Error:", error)


if __name__ == "__main__":
    main()
