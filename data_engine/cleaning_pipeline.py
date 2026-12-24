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

        The current dataset is updated only after the operation
        and version creation succeed.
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