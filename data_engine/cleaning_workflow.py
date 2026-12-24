
import pandas as pd

from data_engine.cleaner import handle_missing_values
from data_engine.duplicate_handler import remove_duplicates
from data_engine.type_handler import convert_column_type


def _execute_cleaning_action(
    df: pd.DataFrame,
    action: str,
    column=None,
    strategy=None,
    value=None,
    subset=None,
    keep="first",
    target_type=None
) -> pd.DataFrame:
    """
    Execute one supported cleaning operation on a DataFrame copy.
    """

    if action == "handle_missing_values":

        return handle_missing_values(
            df=df,
            column=column,
            strategy=strategy,
            value=value
        )

    elif action == "remove_duplicates":

        return remove_duplicates(
            df=df,
            subset=subset,
            keep=keep
        )

    elif action == "convert_column_type":

        return convert_column_type(
            df=df,
            column=column,
            target_type=target_type
        )

    else:
        raise ValueError(
            f"Unsupported cleaning action: {action}"
        )


def preview_cleaning_action(
    df: pd.DataFrame,
    action: str,
    column=None,
    strategy=None,
    value=None,
    subset=None,
    keep="first",
    target_type=None
) -> dict:
    """
    Preview a cleaning operation without modifying the original data.

    Returns:
        Dictionary containing the proposed cleaned DataFrame
        and a summary of the expected changes.
    """

    preview_df = _execute_cleaning_action(
        df=df,
        action=action,
        column=column,
        strategy=strategy,
        value=value,
        subset=subset,
        keep=keep,
        target_type=target_type
    )

    rows_before = len(df)
    rows_after = len(preview_df)

    columns_before = len(df.columns)
    columns_after = len(preview_df.columns)

    return {
        "action": action,
        "summary": {
            "rows_before": rows_before,
            "rows_after": rows_after,
            "rows_removed": rows_before - rows_after,
            "columns_before": columns_before,
            "columns_after": columns_after
        },
        "preview_data": preview_df
    }


def apply_cleaning_action(
    df: pd.DataFrame,
    action: str,
    *,
    approved: bool,
    column=None,
    strategy=None,
    value=None,
    subset=None,
    keep="first",
    target_type=None
) -> pd.DataFrame:
    """
    Apply a cleaning operation only after explicit approval.

    Returns:
        A cleaned copy of the DataFrame.

    Raises:
        ValueError: If approval has not been given or
                    the requested operation is unsupported.
    """

    if approved is not True:
        raise ValueError(
            "Cleaning operation requires explicit user approval."
        )

    cleaned_df = _execute_cleaning_action(
        df=df,
        action=action,
        column=column,
        strategy=strategy,
        value=value,
        subset=subset,
        keep=keep,
        target_type=target_type
    )

    return cleaned_df
