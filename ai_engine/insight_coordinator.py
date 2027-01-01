from data_engine.insight_discovery import InsightDiscoveryEngine
from data_engine.insight_prioritizer import InsightPrioritizer
from data_engine.recommendation_engine import RecommendationEngine
from ai_engine.insight_explainer import InsightExplainer


class InsightCoordinator:
    """
    Coordinates the complete AI insight generation workflow.

    Workflow:
    1. Discover insights.
    2. Prioritize discovered insights.
    3. Generate recommendations.
    4. Generate AI explanations.
    5. Combine everything into one report.
    """

    def __init__(
        self,
        discovery_engine=None,
        prioritizer=None,
        recommendation_engine=None,
        explainer=None,
    ):
        """
        Initialize the coordinator.

        Optional dependency injection makes the coordinator
        easier to test and maintain.
        """

        self.discovery_engine = (
            discovery_engine or InsightDiscoveryEngine()
        )

        self.prioritizer = (
            prioritizer or InsightPrioritizer()
        )

        self.recommendation_engine = (
            recommendation_engine or RecommendationEngine()
        )

        self.explainer = (
            explainer or InsightExplainer()
        )

    def generate_insight_report(self, df):
        """
        Execute the complete insight generation workflow.

        Parameters
        ----------
        df : pandas.DataFrame
            Dataset to analyze.

        Returns
        -------
        dict
            Complete insight report containing:
            discovery results,
            prioritized insights,
            recommendations,
            AI explanation.
        """

        # Step 1: Discover insights
        discovery_result = (
            self.discovery_engine.discover_insights(df)
        )

        discovered_insights = discovery_result["insights"]

        # Step 2: Prioritize insights
        prioritization_result = (
            self.prioritizer.prioritize_insights(
                discovered_insights
            )
        )

        prioritized_insights = (
            prioritization_result["insights"]
        )

        # Step 3: Generate recommendations
        recommendation_result = (
            self.recommendation_engine.generate_recommendations(
                prioritized_insights
            )
        )

        recommendations = (
            recommendation_result["recommendations"]
        )

        # Step 4: Generate AI explanations
        explanation = self.explainer.explain_insights(
            prioritized_insights,
            recommendations,
        )

        # Step 5: Combine all results
        return {
            "total_insights": len(prioritized_insights),

            "discovery": discovery_result,

            "prioritization": prioritization_result,

            "recommendations": recommendation_result,

            "explanation": explanation,

            "summary": {
                "total_insights": len(prioritized_insights),

                "total_recommendations": len(
                    recommendations
                ),

                "priority_summary": (
                    prioritization_result.get(
                        "priority_summary", {}
                    )
                ),

                "discovery_warnings": (
                    discovery_result.get("warnings", [])
                ),
            },
        }