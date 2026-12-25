
from data_engine.loader import load_dataset
from data_engine.profiler import generate_profile
from ai_engine.unified_coordinator import UnifiedCoordinator


def display_provider_info(title, request_info):
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)

    if request_info:
        print("Provider:", request_info.get("provider"))
        print("Model:", request_info.get("model"))
        print("Key number:", request_info.get("key_number"))
    else:
        print("Provider information is unavailable.")


def main():
    print("\n" + "=" * 60)
    print("                 INSIGHTAI")
    print("       AI-Powered Data Analysis Platform")
    print("=" * 60)

    # Step 1: Load the dataset.
    print("\n[1] Loading dataset...")

    dataset_path = "data/sales_data.csv"
    df = load_dataset(dataset_path)

    print("Dataset loaded successfully!")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(f"Column names: {list(df.columns)}")

    # Step 2: Display dataset profile.
    print("\n[2] Generating dataset profile...")

    profile = generate_profile(df)
    print(profile)

    # Step 3: Initialize the unified coordinator.
    print("\n[3] Initializing InsightAI...")

    coordinator = UnifiedCoordinator()

    print("Unified AI pipeline initialized successfully!")

    # Step 4: Accept a natural-language request.
    print("\n[4] Enter your request.")

    question = input("\nWhat would you like to know about your data? ")

    if not question.strip():
        print("\nNo question provided. Exiting InsightAI.")
        return

    # Step 5: Process the request.
    print("\n[5] Processing your request...")
    print("Please wait while InsightAI works on it.")

    response = coordinator.process(question, df)

    # Step 6: Display the response.
    print("\n" + "=" * 60)
    print("                 INSIGHTAI RESULT")
    print("=" * 60)

    print("\nRequest Type:", response["intent"])

    if response["status"] == "unsupported":
        print("\nYour request is not supported.")
        print("Reason:", response["reason"])
        print("Message:", response["message"])

    elif response["intent"] == "analysis":

        analysis = response["analysis"]

        if analysis["status"] == "success":
            print("\nGenerated Analysis Plan:")
            print(analysis["plan"])

            print("\nValidated Analysis Plan:")
            print(analysis["validated_plan"])

            print("\nVerified Python Analysis Result:")
            print(analysis["result"])

            print("\nAI Explanation:")
            print(analysis["explanation"])

        else:
            print("\nAnalysis Status:", analysis["status"])
            print("Message:", analysis.get("message"))

    elif response["intent"] == "visualization":

        print("\nGenerated Visualization Plan:")
        print(response["plan"])

        print("\nChart created successfully!")

        chart = response["chart"]

        print("Chart type:", response["plan"]["chart_type"])
        print("Chart title:", chart.layout.title.text)

        print("\nOpening interactive chart...")
        chart.show()

    # Step 7: Display provider information.
    routing_info = (
        coordinator.router
        .provider_manager
        .last_request_info
    )

    display_provider_info(
        "REQUEST ROUTER PROVIDER",
        routing_info
    )

    workflow_info = None

    if response["intent"] == "analysis":
        workflow_info = (
            coordinator.analysis_coordinator
            .planner.provider_manager.last_request_info
        )

    elif response["intent"] == "visualization":
        workflow_info = (
            coordinator.visualization_planner
            .provider_manager.last_request_info
        )

    if response["intent"] != "unsupported":
        display_provider_info(
            "WORKFLOW PROVIDER",
            workflow_info
        )

    print("\n" + "=" * 60)
    print("             INSIGHTAI COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
