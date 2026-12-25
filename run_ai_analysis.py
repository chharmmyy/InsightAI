
import pandas as pd

from ai_engine.coordinator import AnalysisCoordinator


def main():
    print("\n" + "=" * 60)
    print("                 INSIGHTAI")
    print("          AI-Powered Data Analysis")
    print("=" * 60)

    # Step 1: Load the dataset
    print("\n[1] Loading dataset...")

    dataset_path = "data/sales_data.csv"
    df = pd.read_csv(dataset_path)

    print(f"Dataset loaded successfully!")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(f"Column names: {list(df.columns)}")

    # Step 2: Initialize the AI analysis coordinator
    print("\n[2] Initializing AI analysis pipeline...")

    coordinator = AnalysisCoordinator()

    print("Analysis pipeline initialized.")

    # Step 3: Ask a natural-language question
    question = "Which product had the highest sales?"

    print("\n[3] User Question:")
    print(question)

    # Step 4: Run the complete analysis
    print("\n[4] Processing question...")
    print("Please wait while InsightAI analyzes the dataset.")

    response = coordinator.analyze(question, df)

    # Step 5: Display the response
    print("\n" + "=" * 60)
    print("                 ANALYSIS RESULT")
    print("=" * 60)

    if response["status"] == "success":

        print("\nGenerated Plan:")
        print(response["plan"])

        print("\nValidated Plan:")
        print(response["validated_plan"])

        print("\nVerified Python Analysis Result:")
        print(response["result"])

        print("\nAI Explanation:")
        print(response["explanation"])

    else:
        print("\nStatus:", response["status"])
        print("Message:", response["message"])

    # Step 6: Display provider information
    print("\n" + "=" * 60)
    print("                 PROVIDER DETAILS")
    print("=" * 60)

    provider_manager = coordinator.planner.provider_manager

    request_info = provider_manager.last_request_info

    if request_info:
        print("Provider:", request_info.get("provider"))
        print("Model:", request_info.get("model"))
        print("Key number:", request_info.get("key_number"))
    else:
        print("Provider information is unavailable.")

    print("\n" + "=" * 60)
    print("             ANALYSIS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()

