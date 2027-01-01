
import pandas as pd

from ai_engine.insight_coordinator import InsightCoordinator


def display_report(report):
    """Display the generated insight report."""

    print("\n" + "=" * 65)
    print("                 INSIGHTAI")
    print("          AI-POWERED INSIGHT REPORT")
    print("=" * 65)

    print("\nINSIGHT SUMMARY")
    print("-" * 65)

    summary = report["summary"]

    print("Total insights:", summary["total_insights"])
    print(
        "Total recommendations:",
        summary["total_recommendations"]
    )

    print("\nPRIORITY DISTRIBUTION")
    print("-" * 65)

    for priority, count in summary["priority_summary"].items():
        print(f"{priority}: {count}")

    print("\nDISCOVERED INSIGHTS")
    print("-" * 65)

    insights = report["prioritization"]["insights"]

    if not insights:
        print("No meaningful insights were discovered.")

    for index, insight in enumerate(insights, start=1):

        print(f"\n{index}. {insight['title']}")

        print("Type:", insight["type"])
        print("Severity:", insight["severity"])
        print("Priority:", insight.get("priority", "Not assigned"))
        print(
            "Priority Score:",
            insight.get("priority_score", "Not available")
        )

        print("Description:", insight["description"])
        print("Evidence:", insight["evidence"])

        if insight["limitations"]:
            print("Limitations:")

            for limitation in insight["limitations"]:
                print("-", limitation)

    print("\nRECOMMENDATIONS")
    print("-" * 65)

    recommendations = (
        report["recommendations"]["recommendations"]
    )

    if not recommendations:
        print("No recommendations were generated.")

    for index, recommendation in enumerate(
        recommendations,
        start=1
    ):

        print(f"\n{index}. {recommendation['recommendation']}")
        print("Reason:", recommendation["reason"])
        print(
            "Expected Benefit:",
            recommendation["expected_benefit"]
        )

    print("\nAI-GENERATED EXPLANATION")
    print("-" * 65)

    print(report["explanation"])

    print("\nDISCOVERY WARNINGS")
    print("-" * 65)

    warnings = summary["discovery_warnings"]

    if warnings:
        for warning in warnings:
            print("-", warning)
    else:
        print("No discovery warnings.")

    print("\n" + "=" * 65)
    print("             INSIGHT REPORT COMPLETED")
    print("=" * 65)


def main():

    print("\n" + "=" * 65)
    print("                 INSIGHTAI")
    print("          AI-POWERED INSIGHT GENERATION")
    print("=" * 65)

    # Step 1: Load dataset
    dataset_path = "data/sales_data.csv"

    print("\n[1] Loading dataset...")

    df = pd.read_csv(dataset_path)

    print("Dataset loaded successfully!")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])
    print("Column names:", list(df.columns))

    # Step 2: Initialize insight coordinator
    print("\n[2] Initializing insight pipeline...")

    coordinator = InsightCoordinator()

    print("Insight pipeline initialized.")

    # Step 3: Generate report
    print("\n[3] Discovering insights...")
    print("Please wait while InsightAI analyzes the dataset.")

    report = coordinator.generate_insight_report(df)

    # Step 4: Display report
    print("\n[4] Generating final report...")

    display_report(report)

    # Step 5: Display provider details
    print("\nAI PROVIDER DETAILS")
    print("-" * 65)

    provider_manager = (
        coordinator.explainer.provider_manager
    )

    request_info = provider_manager.last_request_info

    if request_info:
        print("Provider:", request_info.get("provider"))
        print("Model:", request_info.get("model"))

        latency = request_info.get("latency_seconds")

        if latency is not None:
            print(f"Latency: {latency:.3f} seconds")
        else:
            print("Latency: Not available")

    else:
        print("Provider information is unavailable.")


if __name__ == "__main__":
    main()
