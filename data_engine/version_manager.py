
from copy import deepcopy
from datetime import datetime, timezone

import pandas as pd


class DatasetVersionManager:
    """
    Maintain independent in-memory snapshots of a dataset.

    The original version is created automatically during initialization.
    Restoring an older version creates a new version instead of deleting
    or overwriting existing versions.
    """

    def __init__(self, initial_df: pd.DataFrame):
        if not isinstance(initial_df, pd.DataFrame):
            raise TypeError("Initial dataset must be a Pandas DataFrame.")

        self._versions = {}
        self._next_version_number = 1
        self._latest_version_id = None

        self.create_version(
            initial_df,
            operation="initial_upload"
        )

    def create_version(
        self,
        df: pd.DataFrame,
        operation: str = "cleaning",
        history_entry_id=None,
        restored_from=None
    ) -> dict:
        """
        Store a new independent snapshot of the dataset.

        Returns:
            Metadata describing the newly created version.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Dataset must be a Pandas DataFrame.")

        if not isinstance(operation, str) or not operation.strip():
            raise ValueError("Operation must be a non-empty string.")

        if restored_from is not None and restored_from not in self._versions:
            raise KeyError(f"Version '{restored_from}' does not exist.")

        version_id = f"v{self._next_version_number}"

        metadata = {
            "version_id": version_id,
            "parent_version_id": self._latest_version_id,
            "operation": operation,
            "history_entry_id": history_entry_id,
            "restored_from": restored_from,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": df.columns.tolist()
        }

        self._versions[version_id] = {
            "data": df.copy(deep=True),
            "metadata": metadata
        }

        self._latest_version_id = version_id
        self._next_version_number += 1

        return deepcopy(metadata)

    def get_version(self, version_id: str) -> pd.DataFrame:
        """
        Retrieve an independent copy of a particular dataset version.
        """

        if version_id not in self._versions:
            raise KeyError(f"Version '{version_id}' does not exist.")

        return self._versions[version_id]["data"].copy(deep=True)

    def get_version_metadata(self, version_id: str) -> dict:
        """
        Retrieve metadata for a particular version.
        """

        if version_id not in self._versions:
            raise KeyError(f"Version '{version_id}' does not exist.")

        return deepcopy(
            self._versions[version_id]["metadata"]
        )

    def list_versions(self) -> list:
        """
        Return metadata for all versions in creation order.
        """

        return [
            deepcopy(version["metadata"])
            for version in self._versions.values()
        ]

    def get_latest_version(self) -> pd.DataFrame:
        """
        Retrieve an independent copy of the latest dataset version.
        """

        return self.get_version(self._latest_version_id)

    def get_latest_version_metadata(self) -> dict:
        """
        Retrieve metadata for the latest version.
        """

        return self.get_version_metadata(
            self._latest_version_id
        )

    def restore_version(self, version_id: str) -> dict:
        """
        Restore an older dataset by creating a new version from it.

        Existing versions remain unchanged.

        Returns:
            Metadata for the newly created restored version.
        """

        if version_id not in self._versions:
            raise KeyError(f"Version '{version_id}' does not exist.")

        restored_df = self.get_version(version_id)

        return self.create_version(
            restored_df,
            operation="restore",
            restored_from=version_id
        )

    def __len__(self):
        return len(self._versions)

