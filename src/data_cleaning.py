"""Data cleaning utilities: deduplication, type conversion, missing values."""

from typing import Literal, Optional

import pandas as pd


def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[list[str]] = None,
    keep: Literal["first", "last", False] = "first",
) -> pd.DataFrame:
    """Remove duplicate rows.

    Parameters
    ----------
    df : pd.DataFrame
    subset : list[str], optional
        Column subset to consider for identifying duplicates.
    keep : {'first', 'last', False}, default 'first'
        Which duplicate to keep.

    Returns
    -------
    pd.DataFrame
    """
    n_before = len(df)
    df_clean = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    n_removed = n_before - len(df_clean)
    print(f"Removed {n_removed} duplicate rows ({n_removed/n_before*100:.1f}%)")
    return df_clean


def handle_missing_values(
    df: pd.DataFrame,
    strategy: Literal["drop", "mean", "median", "mode", "ffill"] = "drop",
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Handle missing values with the specified strategy.

    Parameters
    ----------
    df : pd.DataFrame
    strategy : str, default 'drop'
        One of: 'drop', 'mean', 'median', 'mode', 'ffill'.
    columns : list[str], optional
        Columns to apply the strategy to. Defaults to all columns.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    cols = columns or df.columns.tolist()

    if strategy == "drop":
        df = df.dropna(subset=cols).reset_index(drop=True)
    elif strategy == "mean":
        for col in cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].mean())
    elif strategy == "median":
        for col in cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
    elif strategy == "mode":
        for col in cols:
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])
    elif strategy == "ffill":
        df[cols] = df[cols].ffill()
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return df


def convert_dtypes(
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> pd.DataFrame:
    """Convert column data types.

    Parameters
    ----------
    df : pd.DataFrame
    column_types : dict
        Mapping of column names to target types.
        Supported types: 'int', 'float', 'str', 'category', 'datetime'.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    for col, dtype in column_types.items():
        if col not in df.columns:
            print(f"Warning: column '{col}' not found, skipping.")
            continue
        if dtype == "datetime":
            df[col] = pd.to_datetime(df[col], errors="coerce")
        elif dtype == "category":
            df[col] = df[col].astype("category")
        else:
            df[col] = df[col].astype(dtype)
    return df


def clip_outliers(
    df: pd.DataFrame,
    column: str,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """Clip outliers to specified quantile bounds.

    Parameters
    ----------
    df : pd.DataFrame
    column : str
    lower_quantile : float, default 0.01
    upper_quantile : float, default 0.99

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    lower = df[column].quantile(lower_quantile)
    upper = df[column].quantile(upper_quantile)
    df[column] = df[column].clip(lower, upper)
    print(f"Clipped '{column}' to [{lower:.2f}, {upper:.2f}]")
    return df
