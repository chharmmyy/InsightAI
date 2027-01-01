import pandas as pd

from ai_engine.insight_coordinator import InsightCoordinator
from data_engine.insight_discovery import InsightDiscoveryEngine
from data_engine.insight_prioritizer import InsightPrioritizer
from data_engine.recommendation_engine import RecommendationEngine


class FakeExplainer:
    """Avoid real API calls during integration testing."""

    def __init__(self):
        self.received_insights = None
        self.received_recommendations = None

    def explain_insights(self, insights, recommendations):
        self.received_insights = insights
        self.received_recommendations = recommendations

        return (
            f"Successfully explained {len(insights)} insights."
        )


def create_sample_dataset():
    """Create a dataset with meaningful patterns."""

    return pd.DataFrame({
        "Region": [
            "North", "South", "East", "West",
            "North", "South", "East", "West",
            "North", "South", "East", "West",
            "North", "South", "East", "West",
        ],
        "Sales": [
            100, 180, 250, 350,
            110, 190, 260, 360,
            120, 200, 270, 370,
            130, 210, 280, 380,
        ],
        "Quantity": [
            10, 18, 25, 35,
            11, 19, 26, 36,
            12, 20, 27, 37,
            13, 21, 28, 38,
        ],
    })


def test_real_insight_pipeline_integration():

    df = create_sample_dataset()

    explainer = FakeExplainer()

    coordinator = InsightCoordinator(
        discovery_engine=InsightDiscoveryEngine(),
        prioritizer=InsightPrioritizer(),
        recommendation_engine=RecommendationEngine(),
        explainer=explainer,
    )

    result = coordinator.generate_insight_report(df)

    # Verify the complete report
    assert isinstance(result, dict)

    # Verify discovery
    assert "insights" in result["discovery"]
    assert isinstance(result["discovery"]["insights"], list)

    # Verify prioritization
    assert "insights" in result["prioritization"]

    # Verify recommendations
    assert "recommendations" in result["recommendations"]
    assert isinstance(
        result["recommendations"]["recommendations"],
        list,
    )

    # Verify counts
    assert result["total_insights"] == len(
        result["prioritization"]["insights"]
    )

    assert result["summary"]["total_recommendations"] == len(
        result["recommendations"]["recommendations"]
    )

    # Verify the explainer received the real pipeline outputs
    assert explainer.received_insights == (
        result["prioritization"]["insights"]
    )

    assert explainer.received_recommendations == (
        result["recommendations"]["recommendations"]
    )

    # Verify the explanation
    assert isinstance(result["explanation"], str)
    assert "Successfully explained" in result["explanation"]