
import pandas as pd
import pytest

from data_engine.cleaning_history import CleaningHistory


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [100, None, 100]
    })


# 1. Record a successful cleaning operation.
def test_record_successful_duplicate_removal(sample_df):

    history = CleaningHistory()

    result = history.apply_and_record(
        sample_df,
        action="remove_duplicates",
        approved=True
    )

    entry = result["history_entry"]

    assert entry["id"] == 1
    assert entry["action"] == "remove_duplicates"
    assert entry["before"]["rows"] == 3
    assert entry["after"]["rows"] == 2
    assert entry["changes"]["rows_removed"] == 1


# 2. Record missing-value changes.
def test_record_missing_value_handling():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    history = CleaningHistory()

    result = history.apply_and_record(
        df,
        action="handle_missing_values",
        approved=True,
        column="Sales",
        strategy="fill_median"
    )

    entry = result["history_entry"]

    assert entry["before"]["total_missing_values"] == 1
    assert entry["after"]["total_missing_values"] == 0
    assert entry["changes"]["missing_values_removed"] == 1
    assert entry["affected_columns"] == ["Sales"]


# 3. Record type conversion.
def test_record_type_conversion():

    df = pd.DataFrame({
        "Sales": ["100", "200", "300"]
    })

    history = CleaningHistory()

    result = history.apply_and_record(
        df,
        action="convert_column_type",
        approved=True,
        column="Sales",
        target_type="integer"
    )

    assert result["history_entry"]["action"] == (
        "convert_column_type"
    )
    assert result["history_entry"]["affected_columns"] == [
        "Sales"
    ]


# 4. Assign unique IDs to history entries.
def test_history_entries_have_sequential_ids():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    history = CleaningHistory()

    history.apply_and_record(
        df,
        action="handle_missing_values",
        approved=True,
        column="Sales",
        strategy="fill_mean"
    )

    history.apply_and_record(
        df,
        action="handle_missing_values",
        approved=True,
        column="Sales",
        strategy="fill_median"
    )

    assert [entry["id"] for entry in history.get_history()] == [
        1, 2
    ]


# 5. Retrieve a specific history entry.
def test_get_history_entry(sample_df):

    history = CleaningHistory()

    history.apply_and_record(
        sample_df,
        action="remove_duplicates",
        approved=True
    )

    entry = history.get_history_entry(1)

    assert entry is not None
    assert entry["id"] == 1


# 6. Return None for a nonexistent history entry.
def test_get_nonexistent_history_entry():

    history = CleaningHistory()

    assert history.get_history_entry(99) is None


# 7. Reject operations without approval.
def test_unapproved_operation_is_not_recorded(sample_df):

    history = CleaningHistory()

    with pytest.raises(
        ValueError,
        match="explicit user approval"
    ):
        history.apply_and_record(
            sample_df,
            action="remove_duplicates",
            approved=False
        )

    assert len(history) == 0


# 8. Failed operations must not be recorded.
def test_failed_operation_is_not_recorded():

    df = pd.DataFrame({
        "Sales": ["one", "two", "three"]
    })

    history = CleaningHistory()

    with pytest.raises(ValueError):
        history.apply_and_record(
            df,
            action="convert_column_type",
            approved=True,
            column="Sales",
            target_type="integer"
        )

    assert len(history) == 0


# 9. Original DataFrame must remain unchanged.
def test_original_dataframe_remains_unchanged(sample_df):

    history = CleaningHistory()
    original_df = sample_df.copy()

    history.apply_and_record(
        sample_df,
        action="remove_duplicates",
        approved=True
    )

    pd.testing.assert_frame_equal(sample_df, original_df)


# 10. History entries must be independent between instances.
def test_history_instances_are_independent(sample_df):

    first_history = CleaningHistory()
    second_history = CleaningHistory()

    first_history.apply_and_record(
        sample_df,
        action="remove_duplicates",
        approved=True
    )

    assert len(first_history) == 1
    assert len(second_history) == 0


# 11. Clearing history resets its ID sequence.
def test_clear_history_resets_ids():

    df = pd.DataFrame({
        "Sales": [100, None, 300]
    })

    history = CleaningHistory()

    history.apply_and_record(
        df,
        action="handle_missing_values",
        approved=True,
        column="Sales",
        strategy="fill_mean"
    )

    history.clear_history()

    assert len(history) == 0

    result = history.apply_and_record(
        df,
        action="handle_missing_values",
        approved=True,
        column="Sales",
        strategy="fill_median"
    )

    assert result["history_entry"]["id"] == 1


# 12. Returned history cannot modify internal records.
def test_returned_history_is_a_copy(sample_df):

    history = CleaningHistory()

    history.apply_and_record(
        sample_df,
        action="remove_duplicates",
        approved=True
    )

    external_history = history.get_history()

    external_history[0]["action"] = "modified"

    assert history.get_history()[0]["action"] == (
        "remove_duplicates"
    )


# 13. Track duplicate column names safely.
def test_history_supports_duplicate_column_names():

    df = pd.DataFrame(
        [[100, 200], [100, 200]],
        columns=["Sales", "Sales"]
    )

    history = CleaningHistory()

    result = history.apply_and_record(
        df,
        action="remove_duplicates",
        approved=True
    )

    assert result["history_entry"]["before"]["columns"] == 2
    assert result["history_entry"]["after"]["rows"] == 1
    assert result["history_entry"]["affected_columns"] == [
        "Sales", "Sales"
    ]


# 14. Record the timestamp in UTC.
def test_history_timestamp_is_timezone_aware(sample_df):

    history = CleaningHistory()

    result = history.apply_and_record(
        sample_df,
        action="remove_duplicates",
        approved=True
    )

    timestamp = result["history_entry"]["timestamp"]

    assert timestamp.endswith("+00:00")
