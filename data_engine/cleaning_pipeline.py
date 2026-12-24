
from copy import deepcopy

from data_engine.cleaning_intelligence import (
    generate_cleaning_strategy_report
)
import pandas as pd

from data_engine.cleaning_history import CleaningHistory
from data_engine.cleaning_workflow import preview_cleaning_action
from data_engine.loader import load_dataset
from data_engine.quality_report import generate_data_quality_report
from data_engine.version_manager import DatasetVersionManager


class DataCleaningPipeline:
    """
    Coordinate dataset quality analysis, cleaning, history,
    and dataset versioning.
    """

    def __init__(self, df: pd.DataFrame):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Dataset must be a Pandas DataFrame.")

        self._current_df = df.copy(deep=True)

        self._history = CleaningHistory()
        self._version_manager = DatasetVersionManager(
            self._current_df
        )

    @classmethod
    def from_file(cls, file_path: str):
        """
        Load a CSV or Excel dataset and initialize the pipeline.
        """
        df = load_dataset(file_path)
        return cls(df)

    def get_quality_report(self) -> dict:
        """
        Generate a quality report for the current dataset.
        """
        return generate_data_quality_report(self._current_df)

    def get_cleaning_recommendations(self) -> dict:
        """
        Retrieve cleaning recommendations for the current dataset.
        """
        report = self.get_quality_report()
        return report["cleaning_recommendations"]

    def preview_cleaning(
        self,
        action: str,
        **parameters
    ) -> dict:
        """
        Preview a cleaning operation without changing the dataset.
        """
        return preview_cleaning_action(
            df=self._current_df,
            action=action,
            **parameters
        )

    def apply_cleaning(
        self,
        action: str,
        *,
        approved: bool,
        **parameters
    ) -> dict:
        """
        Apply an approved cleaning operation, record its history,
        and create a new dataset version.
        """
        result = self._history.apply_and_record(
            self._current_df,
            action,
            approved=approved,
            **parameters
        )

        cleaned_df = result["cleaned_data"]
        history_entry = result["history_entry"]

        version_metadata = self._version_manager.create_version(
            cleaned_df,
            operation=action,
            history_entry_id=history_entry["id"]
        )

        self._current_df = cleaned_df.copy(deep=True)

        return {
            "cleaned_data": self.get_current_data(),
            "history_entry": history_entry,
            "version_metadata": version_metadata
        }

    def get_current_data(self) -> pd.DataFrame:
        """
        Retrieve an independent copy of the current dataset.
        """
        return self._current_df.copy(deep=True)

    def get_cleaning_history(self) -> list:
        """
        Retrieve all successful cleaning operations.
        """
        return self._history.get_history()

    def get_versions(self) -> list:
        """
        Retrieve metadata for all dataset versions.
        """
        return self._version_manager.list_versions()

    def get_version(self, version_id: str) -> pd.DataFrame:
        """
        Retrieve a specific saved dataset version.
        """
        return self._version_manager.get_version(version_id)

    def restore_version(self, version_id: str) -> dict:
        """
        Restore an earlier dataset version.

        Restoring creates a new version and updates the current
        dataset without deleting existing versions.
        """
        metadata = self._version_manager.restore_version(
            version_id
        )

        self._current_df = (
            self._version_manager.get_latest_version()
        )

        return {
            "restored_data": self.get_current_data(),
            "version_metadata": metadata
        }

    def get_cleaning_strategy_report(self) -> dict:
        """
        Generate prioritized cleaning recommendations
        with intelligently selected cleaning strategies.
        """
        return generate_cleaning_strategy_report(
            self._current_df
        )

    def preview_recommended_cleaning(
        self,
        recommendation: dict
    ) -> dict:
        """
        Preview a cleaning operation selected by the
        intelligent cleaning strategy system.
        """
        if not isinstance(recommendation, dict):
            raise TypeError("Recommendation must be a dictionary.")

        if recommendation.get("status") != "ready_for_preview":
            raise ValueError(
                "This recommendation is not ready for preview. "
                "Manual review may be required."
            )

        action = recommendation.get("action")
        parameters = recommendation.get("parameters")

        if not action:
            raise ValueError(
                "No supported cleaning action was selected."
            )

        if not isinstance(parameters, dict):
            raise ValueError(
                "Recommendation parameters must be a dictionary."
            )

        return self.preview_cleaning(
            action=action,
            **parameters
        )

    def preview_recommended_cleaning_batch(
        self,
        recommendations: list
    ) -> dict:
        """
        Preview multiple recommended cleaning operations sequentially.

        Each operation is previewed against the result of the
        previous operation. The original dataset is never modified.

        Manual-review recommendations are skipped and reported.
        If an eligible operation fails, the method stops immediately.
        """
        if not isinstance(recommendations, list):
            raise TypeError(
                "Recommendations must be provided as a list."
            )

        if not recommendations:
            raise ValueError(
                "At least one recommendation is required."
            )

        working_df = self._current_df.copy(deep=True)

        initial_rows = len(working_df)
        initial_columns = len(working_df.columns)

        step_previews = []
        manual_review = []

        for index, recommendation in enumerate(
            recommendations,
            start=1
        ):
            if not isinstance(recommendation, dict):
                raise TypeError(
                    f"Recommendation {index} must be a dictionary."
                )

            status = recommendation.get("status")

            if status == "manual_review":
                manual_review.append({
                    "step": index,
                    "recommendation": recommendation
                })
                continue

            if status != "ready_for_preview":
                raise ValueError(
                    f"Recommendation {index} has an unsupported status."
                )

            action = recommendation.get("action")
            parameters = recommendation.get("parameters")

            if not isinstance(action, str) or not action.strip():
                raise ValueError(
                    f"Recommendation {index} has no valid cleaning action."
                )

            if not isinstance(parameters, dict):
                raise ValueError(
                    f"Recommendation {index} parameters must be a dictionary."
                )

            # Preview against the result of the previous operation.
            preview = preview_cleaning_action(
                df=working_df,
                action=action,
                **parameters
            )

            working_df = preview["preview_data"].copy(deep=True)

            step_previews.append({
                "step": index,
                "action": action,
                "parameters": parameters.copy(),
                "summary": preview["summary"]
            })

        return {
            "steps": step_previews,
            "manual_review": manual_review,
            "summary": {
                "operations_previewed": len(step_previews),
                "operations_requiring_manual_review": len(manual_review),
                "rows_before": initial_rows,
                "rows_after": len(working_df),
                "columns_before": initial_columns,
                "columns_after": len(working_df.columns)
            },
            "final_preview_data": working_df.copy(deep=True)
        }

    def apply_recommended_cleaning_batch(
        self,
        recommendations: list,
        *,
        approved: bool
    ) -> dict:
        """
        Apply multiple recommended cleaning operations sequentially.

        All operations require explicit batch approval. Manual-review
        recommendations are skipped and reported.

        The dataset, history, and version manager are staged on deep copies.
        Live pipeline state is committed only after every eligible operation
        succeeds. Any failure therefore leaves live state unchanged.
        """
        if approved is not True:
            raise ValueError(
                "Batch cleaning requires explicit user approval."
            )

        if not isinstance(recommendations, list):
            raise TypeError(
                "Recommendations must be provided as a list."
            )

        if not recommendations:
            raise ValueError(
                "At least one recommendation is required."
            )

        eligible_recommendations = []
        manual_review = []

        # Validate the complete batch before performing any operation.
        for index, recommendation in enumerate(
            recommendations,
            start=1
        ):
            if not isinstance(recommendation, dict):
                raise TypeError(
                    f"Recommendation {index} must be a dictionary."
                )

            status = recommendation.get("status")

            if status == "manual_review":
                manual_review.append({
                    "step": index,
                    "recommendation": deepcopy(recommendation)
                })
                continue

            if status != "ready_for_preview":
                raise ValueError(
                    f"Recommendation {index} has an unsupported status."
                )

            action = recommendation.get("action")
            parameters = recommendation.get("parameters")

            if not isinstance(action, str) or not action.strip():
                raise ValueError(
                    f"Recommendation {index} has no valid cleaning action."
                )

            if not isinstance(parameters, dict):
                raise ValueError(
                    f"Recommendation {index} parameters must be a dictionary."
                )

            eligible_recommendations.append({
                "step": index,
                "action": action,
                "parameters": deepcopy(parameters)
            })

        rows_before = len(self._current_df)
        columns_before = len(self._current_df.columns)

        # Stage all mutable state. The live pipeline remains untouched.
        working_df = self._current_df.copy(deep=True)
        staged_history = deepcopy(self._history)
        staged_version_manager = deepcopy(self._version_manager)

        step_results = []

        for item in eligible_recommendations:
            result = staged_history.apply_and_record(
                working_df,
                item["action"],
                approved=True,
                **item["parameters"]
            )

            cleaned_df = result["cleaned_data"]
            history_entry = result["history_entry"]

            version_metadata = staged_version_manager.create_version(
                cleaned_df,
                operation=item["action"],
                history_entry_id=history_entry["id"]
            )

            working_df = cleaned_df.copy(deep=True)

            step_results.append({
                "step": item["step"],
                "action": item["action"],
                "parameters": deepcopy(item["parameters"]),
                "history_entry": history_entry,
                "version_metadata": version_metadata
            })

        # Commit only after every operation and version creation succeeds.
        self._current_df = working_df.copy(deep=True)
        self._history = staged_history
        self._version_manager = staged_version_manager

        return {
            "cleaned_data": self.get_current_data(),
            "steps": step_results,
            "manual_review": manual_review,
            "summary": {
                "operations_applied": len(step_results),
                "operations_requiring_manual_review": len(manual_review),
                "rows_before": rows_before,
                "rows_after": len(self._current_df),
                "columns_before": columns_before,
                "columns_after": len(self._current_df.columns),
                "versions_created": len(step_results)
            }
        }

    def apply_recommended_cleaning(
        self,
        recommendation: dict,
        *,
        approved: bool
    ) -> dict:
        """
        Apply an intelligently recommended cleaning operation
        only after explicit user approval.
        """
        if not isinstance(recommendation, dict):
            raise TypeError("Recommendation must be a dictionary.")

        if recommendation.get("status") != "ready_for_preview":
            raise ValueError(
                "This recommendation is not ready for execution."
            )

        if not approved:
            raise ValueError(
                "Cleaning operation requires user approval."
            )

        action = recommendation.get("action")
        parameters = recommendation.get("parameters")

        if not action:
            raise ValueError(
                "No supported cleaning action was selected."
            )

        if not isinstance(parameters, dict):
            raise ValueError(
                "Recommendation parameters must be a dictionary."
            )

        return self.apply_cleaning(
            action=action,
            approved=approved,
            **parameters
        )
