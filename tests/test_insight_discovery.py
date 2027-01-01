
import pandas as pd
import pytest

from data_engine.insight_discovery import InsightDiscoveryEngine


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Date": pd.date_range("2026-01-01", periods=8, freq="MS"),
        "Region": ["North", "South", "East", "West"] * 2,
        "Sales": [100, 150, 120, 180, 110, 160, 130, 500],
        "Quantity": [10, 15, 12, 18, 11, 16, 13, 50],
    })


def test_discover_insights_returns_report(sample_dataframe):
    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(sample_dataframe)

    assert isinstance(report, dict)
    assert "total_insights" in report
    assert "insights" in report
    assert "summary" in report
    assert "warnings" in report


def test_discover_insights_identifies_performance(
    sample_dataframe,
):
    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(sample_dataframe)

    performance = [
        item for item in report["insights"]
        if item["type"] == "performance"
    ]

    assert len(performance) >= 1

    sales_insight = next(
        item for item in performance
        if item["evidence"].get("metric_column") == "Sales"
    )

    assert sales_insight["evidence"]["highest_mean_category"] == "West"
    assert sales_insight["evidence"]["lowest_mean_category"] == "North"


def test_discover_insights_identifies_trends(
    sample_dataframe,
):
    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(sample_dataframe)

    trends = [
        item for item in report["insights"]
        if item["type"] == "trend"
    ]

    assert len(trends) >= 1

    assert any(
        item["evidence"]["trend_direction"]["direction"] == "increasing"
        for item in trends
    )


def test_discover_insights_identifies_anomalies():
    df = pd.DataFrame({
        "Sales": [10] * 19 + [1000]
    })

    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(df)

    anomalies = [
        item for item in report["insights"]
        if item["type"] == "anomaly"
    ]

    assert len(anomalies) >= 1
    assert anomalies[0]["evidence"]["anomaly_count"] >= 1


def test_discover_insights_identifies_relationships(
    sample_dataframe,
):
    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(sample_dataframe)

    relationships = [
        item for item in report["insights"]
        if item["type"] == "relationship"
    ]

    assert len(relationships) >= 1


def test_discover_insights_identifies_quality_issues(
    sample_dataframe,
):
    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(sample_dataframe)

    quality_insights = [
        item for item in report["insights"]
        if item["type"] == "data_quality"
    ]

    assert len(quality_insights) >= 1


def test_insights_have_standardized_structure(
    sample_dataframe,
):
    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(sample_dataframe)

    for insight in report["insights"]:

        assert "id" in insight
        assert "type" in insight
        assert "title" in insight
        assert "description" in insight
        assert "evidence" in insight
        assert "severity" in insight
        assert "limitations" in insight


def test_insight_ids_are_unique(sample_dataframe):
    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(sample_dataframe)

    ids = [
        insight["id"]
        for insight in report["insights"]
    ]

    assert len(ids) == len(set(ids))


def test_invalid_input_type_is_rejected():
    engine = InsightDiscoveryEngine()

    with pytest.raises(TypeError):
        engine.discover_insights([1, 2, 3])


def test_empty_dataframe_is_rejected():
    engine = InsightDiscoveryEngine()

    with pytest.raises(ValueError):
        engine.discover_insights(pd.DataFrame())


def test_duplicate_columns_are_rejected():
    df = pd.DataFrame(
        [[100, 200]],
        columns=["Sales", "Sales"]
    )

    engine = InsightDiscoveryEngine()

    with pytest.raises(ValueError):
        engine.discover_insights(df)


def test_other_discovery_continues_after_relationship_failure(
    sample_dataframe,
    monkeypatch,
):
    import data_engine.insight_discovery as discovery_module

    def failing_relationship(*args, **kwargs):
        raise RuntimeError("Simulated relationship failure")

    monkeypatch.setattr(
        discovery_module,
        "generate_relationship_insights",
        failing_relationship,
    )

    engine = InsightDiscoveryEngine()

    report = engine.discover_insights(sample_dataframe)

    # Other discovery categories should still work.
    discovered_types = {
        item["type"] for item in report["insights"]
    }

    assert "trend" in discovered_types
    assert "data_quality" in discovered_types

    # Both modules using this dependency should report warnings.
    assert len(report["warnings"]) >= 1
