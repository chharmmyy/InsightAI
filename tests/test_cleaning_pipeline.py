
import pandas as pd
import pytest

from data_engine.cleaning_pipeline import DataCleaningPipeline


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Mobile", "Tablet"],
        "Sales": [100, 200, 200, None],
        "Region": ["West", "North", "North", "South"]
    })


@pytest.fixture
def pipeline(sample_df):
    return DataCleaningPipeline(sample_df)


# 1. Initialize the pipeline and its original version.
def test_pipeline_initialization(sample_df):

    pipeline = DataCleaningPipeline(sample_df)

    assert len(pipeline.get_versions()) == 1
    assert pipeline.get_versions()[0]["version_id"] == "v1"

    pd.testing.assert_frame_equal(
        pipeline.get_current_data(),
        sample_df
    )


# 2. Reject invalid initial input.
def test_reject_non_dataframe_input():

    with pytest.raises(TypeError):
        DataCleaningPipeline([1, 2, 3])


# 3. Generate a quality report.
def test_get_quality_report(pipeline):

    report = pipeline.get_quality_report()

    assert "overall_status" in report
    assert "dataset_profile" in report
    assert "validation" in report
    assert "cleaning_recommendations" in report


# 4. Retrieve cleaning recommendations.
def test_get_cleaning_recommendations(pipeline):

    recommendations = pipeline.get_cleaning_recommendations()

    assert "recommendations" in recommendations
    assert recommendations["total_recommendations"] > 0


# 5. Preview an operation without modifying current data.
def test_preview_cleaning_preserves_current_data(
    pipeline,
    sample_df
):

    preview = pipeline.preview_cleaning(
        action="remove_duplicates"
    )

    assert preview["summary"]["rows_removed"] == 1

    pd.testing.assert_frame_equal(
        pipeline.get_current_data(),
        sample_df
    )

    assert len(pipeline.get_versions()) == 1
    assert len(pipeline.get_cleaning_history()) == 0


# 6. Apply cleaning after approval.
def test_apply_cleaning_updates_current_data(pipeline):

    result = pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    current_df = pipeline.get_current_data()

    assert len(current_df) == 3
    assert len(result["cleaned_data"]) == 3


# 7. Record cleaning history.
def test_apply_cleaning_records_history(pipeline):

    result = pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    history = pipeline.get_cleaning_history()

    assert len(history) == 1
    assert history[0]["action"] == "remove_duplicates"
    assert history[0]["id"] == result["history_entry"]["id"]


# 8. Create a new version after successful cleaning.
def test_apply_cleaning_creates_dataset_version(pipeline):

    result = pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    versions = pipeline.get_versions()

    assert len(versions) == 2
    assert versions[-1]["version_id"] == "v2"
    assert versions[-1]["history_entry_id"] == (
        result["history_entry"]["id"]
    )


# 9. Reject unapproved cleaning.
def test_unapproved_cleaning_is_rejected(
    pipeline,
    sample_df
):

    with pytest.raises(ValueError):
        pipeline.apply_cleaning(
            action="remove_duplicates",
            approved=False
        )

    assert len(pipeline.get_cleaning_history()) == 0
    assert len(pipeline.get_versions()) == 1

    pd.testing.assert_frame_equal(
        pipeline.get_current_data(),
        sample_df
    )


# 10. Failed cleaning must not update pipeline state.
def test_failed_cleaning_does_not_update_pipeline(
    pipeline,
    sample_df
):

    with pytest.raises(ValueError):
        pipeline.apply_cleaning(
            action="unsupported_action",
            approved=True
        )

    assert len(pipeline.get_cleaning_history()) == 0
    assert len(pipeline.get_versions()) == 1

    pd.testing.assert_frame_equal(
        pipeline.get_current_data(),
        sample_df
    )


# 11. Retrieve a particular version.
def test_get_specific_version(pipeline, sample_df):

    pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    original = pipeline.get_version("v1")

    pd.testing.assert_frame_equal(original, sample_df)


# 12. Restore an older version.
def test_restore_previous_version(pipeline, sample_df):

    pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    result = pipeline.restore_version("v1")

    pd.testing.assert_frame_equal(
        result["restored_data"],
        sample_df
    )

    assert result["version_metadata"]["version_id"] == "v3"
    assert result["version_metadata"]["restored_from"] == "v1"


# 13. Restore must not delete previous versions.
def test_restore_preserves_existing_versions(pipeline):

    pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    pipeline.restore_version("v1")

    versions = pipeline.get_versions()

    assert len(versions) == 3
    assert [item["version_id"] for item in versions] == [
        "v1", "v2", "v3"
    ]


# 14. Restoring a version must not create a cleaning entry.
def test_restore_does_not_create_cleaning_history(pipeline):

    pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    history_before = pipeline.get_cleaning_history()

    pipeline.restore_version("v1")

    history_after = pipeline.get_cleaning_history()

    assert len(history_before) == len(history_after)


# 15. Reject restoring an unknown version.
def test_restore_nonexistent_version(pipeline):

    with pytest.raises(KeyError):
        pipeline.restore_version("v99")

    assert len(pipeline.get_versions()) == 1


# 16. Return independent copies of the current dataset.
def test_current_data_is_independent(pipeline):

    retrieved = pipeline.get_current_data()
    retrieved.loc[0, "Sales"] = 9999

    current = pipeline.get_current_data()

    assert current.loc[0, "Sales"] == 100


# 17. Support multiple cleaning operations.
def test_multiple_cleaning_operations(pipeline):

    pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    pipeline.apply_cleaning(
        action="handle_missing_values",
        approved=True,
        column="Sales",
        strategy="fill_mean"
    )

    assert len(pipeline.get_cleaning_history()) == 2
    assert len(pipeline.get_versions()) == 3
    assert pipeline.get_current_data()["Sales"].isna().sum() == 0


# 18. Load a dataset directly from a file.
def test_create_pipeline_from_file(tmp_path):

    file_path = tmp_path / "sales.csv"

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile"],
        "Sales": [100, 200]
    })

    df.to_csv(file_path, index=False)

    pipeline = DataCleaningPipeline.from_file(str(file_path))

    pd.testing.assert_frame_equal(
        pipeline.get_current_data(),
        df
    )

    assert len(pipeline.get_versions()) == 1


# 19. Reject missing file during initialization.
def test_from_file_rejects_missing_file(tmp_path):

    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        DataCleaningPipeline.from_file(str(file_path))


# 20. History and version metadata remain linked.
def test_history_and_version_metadata_are_linked(pipeline):

    result = pipeline.apply_cleaning(
        action="remove_duplicates",
        approved=True
    )

    history_id = result["history_entry"]["id"]
    version_id = result["version_metadata"]["version_id"]

    version_metadata = next(
        item for item in pipeline.get_versions()
        if item["version_id"] == version_id
    )

    assert version_metadata["history_entry_id"] == history_id


def test_apply_recommended_cleaning_batch():
    import pandas as pd
    from data_engine.cleaning_pipeline import DataCleaningPipeline

    df = pd.DataFrame({
        "Sales": [10.0, None, 30.0],
        "Quantity": [1, 2, 3]
    })

    pipeline = DataCleaningPipeline(df)

    recommendations = [
        {
            "status": "ready_for_preview",
            "action": "handle_missing_values",
            "parameters": {
                "column": "Sales",
                "strategy": "fill_mean"
            }
        },
        {
            "status": "ready_for_preview",
            "action": "handle_missing_values",
            "parameters": {
                "column": "Sales",
                "strategy": "fill_median"
            }
        }
    ]

    result = pipeline.apply_recommended_cleaning_batch(
        recommendations,
        approved=True
    )

    assert result["summary"]["operations_applied"] == 2
    assert len(result["steps"]) == 2
    assert len(pipeline.get_cleaning_history()) == 2
    assert len(pipeline.get_versions()) == 3

    assert result["cleaned_data"]["Sales"].isna().sum() == 0


def test_batch_cleaning_rejects_unapproved_execution():
    import pandas as pd
    import pytest
    from data_engine.cleaning_pipeline import DataCleaningPipeline

    pipeline = DataCleaningPipeline(
        pd.DataFrame({"Sales": [10.0, None, 30.0]})
    )

    recommendations = [
        {
            "status": "ready_for_preview",
            "action": "handle_missing_values",
            "parameters": {
                "column": "Sales",
                "strategy": "fill_mean"
            }
        }
    ]

    with pytest.raises(ValueError):
        pipeline.apply_recommended_cleaning_batch(
            recommendations,
            approved=False
        )

    assert pipeline.get_cleaning_history() == []
    assert len(pipeline.get_versions()) == 1


def test_batch_cleaning_skips_manual_review():
    import pandas as pd
    from data_engine.cleaning_pipeline import DataCleaningPipeline

    pipeline = DataCleaningPipeline(
        pd.DataFrame({"Sales": [10.0, None, 30.0]})
    )

    recommendations = [
        {
            "status": "manual_review",
            "reason": "Requires human decision"
        },
        {
            "status": "ready_for_preview",
            "action": "handle_missing_values",
            "parameters": {
                "column": "Sales",
                "strategy": "fill_mean"
            }
        }
    ]

    result = pipeline.apply_recommended_cleaning_batch(
        recommendations,
        approved=True
    )

    assert result["summary"]["operations_applied"] == 1
    assert result["summary"]["operations_requiring_manual_review"] == 1
    assert len(result["manual_review"]) == 1
    assert len(pipeline.get_cleaning_history()) == 1


def test_batch_cleaning_rolls_back_if_a_later_operation_fails():
    import pandas as pd
    import pytest
    from pandas.testing import assert_frame_equal
    from data_engine.cleaning_pipeline import DataCleaningPipeline

    df = pd.DataFrame({
        "Sales": [10.0, None, 30.0],
        "Quantity": [1, 2, 3]
    })

    pipeline = DataCleaningPipeline(df)

    original_data = pipeline.get_current_data()
    original_history_count = len(pipeline.get_cleaning_history())
    original_version_count = len(pipeline.get_versions())

    recommendations = [
        {
            "status": "ready_for_preview",
            "action": "handle_missing_values",
            "parameters": {
                "column": "Sales",
                "strategy": "fill_mean"
            }
        },
        {
            "status": "ready_for_preview",
            "action": "invalid_action",
            "parameters": {}
        }
    ]

    with pytest.raises((ValueError, KeyError)):
        pipeline.apply_recommended_cleaning_batch(
            recommendations,
            approved=True
        )

    assert_frame_equal(pipeline.get_current_data(), original_data)
    assert len(pipeline.get_cleaning_history()) == original_history_count
    assert len(pipeline.get_versions()) == original_version_count
