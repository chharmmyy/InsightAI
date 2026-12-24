
import pandas as pd
import pytest

from data_engine.version_manager import DatasetVersionManager


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [100, 200, 300]
    })


# 1. Automatically create the original version.
def test_initial_version_is_created(sample_df):

    manager = DatasetVersionManager(sample_df)

    assert len(manager) == 1
    assert manager.get_latest_version_metadata()["version_id"] == "v1"
    assert manager.get_latest_version_metadata()["operation"] == "initial_upload"


# 2. Create a new dataset version.
def test_create_new_version(sample_df):

    manager = DatasetVersionManager(sample_df)

    updated_df = sample_df.iloc[:2].copy()

    metadata = manager.create_version(
        updated_df,
        operation="remove_duplicates"
    )

    assert metadata["version_id"] == "v2"
    assert metadata["parent_version_id"] == "v1"
    assert metadata["rows"] == 2


# 3. Preserve the original version.
def test_original_version_remains_unchanged(sample_df):

    manager = DatasetVersionManager(sample_df)

    updated_df = sample_df.iloc[:2].copy()

    manager.create_version(
        updated_df,
        operation="remove_duplicates"
    )

    original = manager.get_version("v1")

    pd.testing.assert_frame_equal(original, sample_df)


# 4. Retrieve a specific version.
def test_get_specific_version(sample_df):

    manager = DatasetVersionManager(sample_df)

    updated_df = sample_df.iloc[:2].copy()

    manager.create_version(updated_df)

    retrieved = manager.get_version("v2")

    pd.testing.assert_frame_equal(retrieved, updated_df)


# 5. Retrieve the latest version.
def test_get_latest_version(sample_df):

    manager = DatasetVersionManager(sample_df)

    updated_df = sample_df.iloc[:2].copy()

    manager.create_version(updated_df)

    latest = manager.get_latest_version()

    pd.testing.assert_frame_equal(latest, updated_df)


# 6. List versions in creation order.
def test_list_versions(sample_df):

    manager = DatasetVersionManager(sample_df)

    manager.create_version(
        sample_df.iloc[:2],
        operation="cleaning"
    )

    manager.create_version(
        sample_df.iloc[:1],
        operation="additional_cleaning"
    )

    versions = manager.list_versions()

    assert len(versions) == 3
    assert [item["version_id"] for item in versions] == [
        "v1", "v2", "v3"
    ]


# 7. Restore an older version without deleting later versions.
def test_restore_older_version(sample_df):

    manager = DatasetVersionManager(sample_df)

    manager.create_version(
        sample_df.iloc[:2],
        operation="cleaning"
    )

    manager.create_version(
        sample_df.iloc[:1],
        operation="additional_cleaning"
    )

    restored_metadata = manager.restore_version("v1")

    restored_df = manager.get_latest_version()

    assert restored_metadata["version_id"] == "v4"
    assert restored_metadata["operation"] == "restore"
    assert restored_metadata["restored_from"] == "v1"

    pd.testing.assert_frame_equal(restored_df, sample_df)

    assert len(manager) == 4


# 8. Restoring an older version records its parent correctly.
def test_restore_records_parent_version(sample_df):

    manager = DatasetVersionManager(sample_df)

    manager.create_version(
        sample_df.iloc[:2]
    )

    metadata = manager.restore_version("v1")

    assert metadata["parent_version_id"] == "v2"
    assert metadata["restored_from"] == "v1"


# 9. Reject an unknown version.
def test_reject_nonexistent_version(sample_df):

    manager = DatasetVersionManager(sample_df)

    with pytest.raises(KeyError):
        manager.get_version("v99")


# 10. Reject restoring an unknown version.
def test_reject_restore_of_nonexistent_version(sample_df):

    manager = DatasetVersionManager(sample_df)

    with pytest.raises(KeyError):
        manager.restore_version("v99")

    assert len(manager) == 1


# 11. Modifying a retrieved DataFrame must not modify its snapshot.
def test_retrieved_dataframe_is_independent(sample_df):

    manager = DatasetVersionManager(sample_df)

    retrieved = manager.get_version("v1")
    retrieved.loc[0, "Sales"] = 9999

    stored = manager.get_version("v1")

    assert stored.loc[0, "Sales"] == 100


# 12. Store cleaning history reference.
def test_store_history_entry_reference(sample_df):

    manager = DatasetVersionManager(sample_df)

    metadata = manager.create_version(
        sample_df,
        operation="handle_missing_values",
        history_entry_id=5
    )

    assert metadata["history_entry_id"] == 5


# 13. Reject invalid dataset input.
def test_reject_non_dataframe_input():

    with pytest.raises(TypeError):
        DatasetVersionManager([1, 2, 3])


# 14. Reject an empty operation name.
def test_reject_empty_operation_name(sample_df):

    manager = DatasetVersionManager(sample_df)

    with pytest.raises(ValueError):
        manager.create_version(
            sample_df,
            operation=""
        )

    assert len(manager) == 1


# 15. Protect internal metadata from external modification.
def test_metadata_is_returned_as_copy(sample_df):

    manager = DatasetVersionManager(sample_df)

    metadata = manager.get_version_metadata("v1")
    metadata["operation"] = "modified"

    stored_metadata = manager.get_version_metadata("v1")

    assert stored_metadata["operation"] == "initial_upload"


# 16. Handle duplicate column names.
def test_versioning_preserves_duplicate_columns():

    df = pd.DataFrame(
        [[100, 200], [300, 400]],
        columns=["Sales", "Sales"]
    )

    manager = DatasetVersionManager(df)

    retrieved = manager.get_version("v1")

    pd.testing.assert_frame_equal(retrieved, df)

    assert manager.get_version_metadata("v1")["column_names"] == [
        "Sales", "Sales"
    ]


# 17. Record timezone-aware timestamps.
def test_version_timestamp_is_timezone_aware(sample_df):

    manager = DatasetVersionManager(sample_df)

    timestamp = manager.get_version_metadata("v1")["timestamp"]

    assert timestamp.endswith("+00:00")


# 18. Keep version numbering sequential after restoration.
def test_version_numbering_after_multiple_restores(sample_df):

    manager = DatasetVersionManager(sample_df)

    manager.create_version(sample_df.iloc[:2])
    manager.restore_version("v1")
    manager.restore_version("v2")

    assert [
        item["version_id"]
        for item in manager.list_versions()
    ] == ["v1", "v2", "v3", "v4"]
