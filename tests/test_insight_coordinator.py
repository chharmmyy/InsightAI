import pandas as pd
import pytest

from ai_engine.insight_coordinator import InsightCoordinator


class FakeDiscoveryEngine:

    def discover_insights(self, df):
        return {
            "insights": [
                {
                    "id": "INS-001",
                    "type": "performance",
                    "title": "Sales vary by region",
                    "description": "Regional sales differ.",
                    "evidence": {
                        "highest_region": "West",
                        "highest_mean": 340.0,
                    },
                    "severity": "high",
                    "limitations": [],
                }
            ],
            "warnings": [],
        }


class FakePrioritizer:

    def prioritize_insights(self, insights):
        prioritized = []

        for insight in insights:
            updated = insight.copy()
            updated["priority"] = "High"
            updated["priority_score"] = 60
            prioritized.append(updated)

        return {
            "insights": prioritized,
            "priority_summary": {
                "High": 1,
            },
        }


class FakeRecommendationEngine:

    def generate_recommendations(self, insights):
        return {
            "recommendations": [
                {
                    "source_insight_id": "INS-001",
                    "recommendation": (
                        "Investigate regional sales differences."
                    ),
                    "reason": "Sales differ across regions.",
                    "expected_benefit": (
                        "Better regional performance understanding."
                    ),
                }
            ]
        }


class FakeExplainer:

    def __init__(self):
        self.received_insights = None
        self.received_recommendations = None

    def explain_insights(self, insights, recommendations):
        self.received_insights = insights
        self.received_recommendations = recommendations

        return "AI explanation of discovered insights."


@pytest.fixture
def coordinator():
    return InsightCoordinator(
        discovery_engine=FakeDiscoveryEngine(),
        prioritizer=FakePrioritizer(),
        recommendation_engine=FakeRecommendationEngine(),
        explainer=FakeExplainer(),
    )


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Region": ["West", "North", "West", "North"],
        "Sales": [300, 100, 380, 110],
    })


def test_coordinator_initialization(coordinator):

    assert coordinator.discovery_engine is not None
    assert coordinator.prioritizer is not None
    assert coordinator.recommendation_engine is not None
    assert coordinator.explainer is not None


def test_generate_insight_report_returns_dictionary(
    coordinator,
    sample_dataframe,
):

    result = coordinator.generate_insight_report(
        sample_dataframe
    )

    assert isinstance(result, dict)


def test_report_contains_all_sections(
    coordinator,
    sample_dataframe,
):

    result = coordinator.generate_insight_report(
        sample_dataframe
    )

    assert "discovery" in result
    assert "prioritization" in result
    assert "recommendations" in result
    assert "explanation" in result
    assert "summary" in result


def test_total_insights_count(
    coordinator,
    sample_dataframe,
):

    result = coordinator.generate_insight_report(
        sample_dataframe
    )

    assert result["total_insights"] == 1


def test_recommendation_count(
    coordinator,
    sample_dataframe,
):

    result = coordinator.generate_insight_report(
        sample_dataframe
    )

    assert result["summary"]["total_recommendations"] == 1


def test_ai_explanation_is_returned(
    coordinator,
    sample_dataframe,
):

    result = coordinator.generate_insight_report(
        sample_dataframe
    )

    assert (
        result["explanation"]
        == "AI explanation of discovered insights."
    )


def test_discovery_warnings_are_preserved(
    coordinator,
    sample_dataframe,
):

    result = coordinator.generate_insight_report(
        sample_dataframe
    )

    assert result["summary"]["discovery_warnings"] == []


def test_prioritized_insights_are_sent_to_explainer(
    coordinator,
    sample_dataframe,
):

    coordinator.generate_insight_report(sample_dataframe)

    received = coordinator.explainer.received_insights

    assert received[0]["priority"] == "High"
    assert received[0]["priority_score"] == 60


def test_recommendations_are_sent_to_explainer(
    coordinator,
    sample_dataframe,
):

    coordinator.generate_insight_report(sample_dataframe)

    received = (
        coordinator.explainer.received_recommendations
    )

    assert received[0]["source_insight_id"] == "INS-001"


def test_empty_discovery_result(
    sample_dataframe,
):

    class EmptyDiscoveryEngine:

        def discover_insights(self, df):
            return {
                "insights": [],
                "warnings": [],
            }

    explainer = FakeExplainer()

    coordinator = InsightCoordinator(
        discovery_engine=EmptyDiscoveryEngine(),
        prioritizer=FakePrioritizer(),
        recommendation_engine=FakeRecommendationEngine(),
        explainer=explainer,
    )

    result = coordinator.generate_insight_report(
        sample_dataframe
    )

    assert result["total_insights"] == 0
    assert result["summary"]["total_recommendations"] == 1
    assert result["explanation"] == (
        "AI explanation of discovered insights."
    )