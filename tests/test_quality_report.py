
import pandas as pd

from data_engine.quality_report import generate_data_quality_report


# 1. Verify all report sections are included.
def test_report_contains_all_sections():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [50000, 30000, 20000]
    })

    report = generate_data_quality_report(df)

    assert "overall_status" in report
    assert "dataset_profile" in report
    assert "validation" in report
    assert "cleaning_recommendations" in report


# 2. A clean dataset should have good status.
def test_clean_dataset_has_good_status():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [50000, 30000, 20000]
    })

    report = generate_data_quality_report(df)

    assert report["overall_status"] == "good"
    assert report["validation"]["is_valid"] is True
    assert report["cleaning_recommendations"]["has_issues"] is False


# 3. Missing values should require review.
def test_missing_values_require_review():

    df = pd.DataFrame({
        "Sales": [100, None, 300, 400]
    })

    report = generate_data_quality_report(df)

    assert report["overall_status"] == "needs_review"
    assert report["cleaning_recommendations"]["has_issues"] is True


# 4. Duplicate rows should appear in recommendations.
def test_duplicate_rows_are_reported():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Laptop"],
        "Sales": [100, 200, 100]
    })

    report = generate_data_quality_report(df)

    issue_counts = report["cleaning_recommendations"]["issue_counts"]

    assert issue_counts["duplicate_rows"] == 1
    assert report["overall_status"] == "needs_review"


# 5. An invalid dataset should have invalid status.
def test_invalid_dataset_status():

    df = pd.DataFrame({
        "Sales": [None, None, None]
    })

    report = generate_data_quality_report(df)

    assert report["overall_status"] == "invalid"
    assert report["validation"]["is_valid"] is False


# 6. Duplicate column names should skip recommendations.
def test_duplicate_column_names_skip_recommendations():

    df = pd.DataFrame(
        [[100, 200], [300, 400]],
        columns=["Sales", "Sales"]
    )

    report = generate_data_quality_report(df)

    assert report["overall_status"] == "invalid"
    assert report["cleaning_recommendations"]["skipped"] is True
    assert report["cleaning_recommendations"]["total_recommendations"] == 0


# 7. The original dataset must remain unchanged.
def test_original_dataframe_remains_unchanged():

    df = pd.DataFrame({
        "Sales": [100, None, 300, 5000]
    })

    original_df = df.copy()

    generate_data_quality_report(df)

    pd.testing.assert_frame_equal(df, original_df)


# 8. Profile information should be correct.
def test_report_contains_correct_profile():

    df = pd.DataFrame({
        "Product": ["Laptop", "Mobile", "Tablet"],
        "Sales": [50000, 30000, 20000]
    })

    report = generate_data_quality_report(df)

    profile = report["dataset_profile"]

    assert profile["rows"] == 3
    assert profile["columns"] == 2
    assert profile["column_names"] == ["Product", "Sales"]
