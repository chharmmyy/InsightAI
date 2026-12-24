
from copy import deepcopy
from datetime import datetime, timezone

import pandas as pd

from data_engine.cleaning_workflow import apply_cleaning_action


class CleaningHistory:
    """
    Maintain an in-memory history of approved cleaning operations.

    Each instance has its own independent history.
    """

    def __init__(self):
        self._history = []
        self._next_id = 1

    @staticmethod
    def _column_labels(columns):
        """
        Generate unique labels for columns, including duplicate names.
        """

        counts = {}

        for column in columns:
            counts[column] = counts.get(column, 0) + 1

        labels = []
        used = set()

        for position, column in enumerate(columns):

            if counts[column] > 1:
                label = f"{column} (column {position + 1})"
            else:
                label = str(column)

            if label in used:
                label = f"{label} [{position + 1}]"

            used.add(label)
            labels.append(label)

        return labels

    @classmethod
    def _dataset_summary(cls, df: pd.DataFrame) -> dict:
        """
        Capture basic dataset quality information.
        """

        labels = cls._column_labels(df.columns)

        missing_values = {
            label: int(df.iloc[:, position].isna().sum())
            for position, label in enumerate(labels)
        }

        return {
            "rows": len(df),
            "columns": len(df.columns),
            "missing_values": missing_values,
            "total_missing_values": int(df.isna().sum().sum())
        }

    @staticmethod
    def _get_affected_columns(
        df: pd.DataFrame,
        action: str,
        parameters: dict
    ) -> list:
        """
        Identify the columns targeted by the cleaning operation.
        """

        if action in {
            "handle_missing_values",
            "convert_column_type"
        }:
            return [parameters["column"]]

        if action == "remove_duplicates":

            subset = parameters.get("subset")

            if subset is None:
                return df.columns.tolist()

            return list(subset)

        return []

    @staticmethod
    def _make_record_value(value):
        """
        Convert parameter values into readable history values.
        """

        if value is None or isinstance(
            value, (str, int, float, bool)
        ):
            return value

        if isinstance(value, (list, tuple)):
            return [
                CleaningHistory._make_record_value(item)
                for item in value
            ]

        return repr(value)

    def apply_and_record(
        self,
        df: pd.DataFrame,
        action: str,
        *,
        approved: bool,
        **parameters
    ) -> dict:
        """
        Apply an approved cleaning operation and record it.

        A history entry is created only after successful execution.

        Returns:
            Dictionary containing the cleaned DataFrame
            and its corresponding history entry.
        """

        # Capture the original dataset information.
        before = self._dataset_summary(df)

        affected_columns = self._get_affected_columns(
            df,
            action,
            parameters
        )

        # Execute the existing controlled cleaning workflow.
        # If this fails, no history entry will be created.
        cleaned_df = apply_cleaning_action(
            df,
            action,
            approved=approved,
            **parameters
        )

        # Capture the result after successful execution.
        after = self._dataset_summary(cleaned_df)

        entry = {
            "id": self._next_id,
            "action": action,
            "parameters": {
                key: self._make_record_value(value)
                for key, value in parameters.items()
            },
            "affected_columns": affected_columns,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "before": before,
            "after": after,
            "changes": {
                "rows_removed": (
                    before["rows"] - after["rows"]
                ),
                "missing_values_removed": (
                    before["total_missing_values"]
                    - after["total_missing_values"]
                )
            }
        }

        self._history.append(entry)
        self._next_id += 1

        return {
            "cleaned_data": cleaned_df,
            "history_entry": deepcopy(entry)
        }

    def get_history(self) -> list:
        """
        Return all history entries in chronological order.
        """

        return deepcopy(self._history)

    def get_history_entry(self, entry_id: int):
        """
        Retrieve one history entry using its ID.
        """

        for entry in self._history:
            if entry["id"] == entry_id:
                return deepcopy(entry)

        return None

    def clear_history(self) -> None:
        """
        Clear all history entries and reset the ID sequence.
        """

        self._history.clear()
        self._next_id = 1

    def __len__(self):
        return len(self._history)
