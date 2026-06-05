"""Exploratory Data Analysis helper functions."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def summary_statistics(df: pd.DataFrame, numeric_only: bool = True) -> pd.DataFrame:
    """Return extended summary statistics including IQR and skewness.

    Parameters
    ----------
    df : pd.DataFrame
    numeric_only : bool, default True

    Returns
    -------
    pd.DataFrame
        Transposed summary table.
    """
    if numeric_only:
        df_num = df.select_dtypes(include="number")
    else:
        df_num = df

    stats = df_num.describe().T
    stats["iqr"] = stats["75%"] - stats["25%"]
    stats["skew"] = df_num.skew()
    stats["kurtosis"] = df_num.kurtosis()
    stats["missing"] = df_num.isnull().sum()
    stats["missing_%"] = (df_num.isnull().mean() * 100).round(2)

    return stats


def missing_data_report(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a report of missing values per column.

    Returns
    -------
    pd.DataFrame
        Sorted by missing percentage descending. Only columns with
        at least one missing value are included.
    """
    missing = df.isnull().sum()
    missing_pct = (df.isnull().mean() * 100).round(2)
    dtype_series = df.dtypes

    report = pd.DataFrame({
        "missing_count": missing,
        "missing_pct": missing_pct,
        "dtype": dtype_series,
    })
    report = report[report["missing_count"] > 0].sort_values(
        "missing_pct", ascending=False
    )
    return report


def plot_distributions(
    df: pd.DataFrame,
    columns: Optional[list[str]] = None,
    *,
    figsize: tuple[int, int] = (14, 4),
    bins: int = 30,
) -> None:
    """Plot histograms with KDE for numeric columns.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str], optional
        Columns to plot. Defaults to all numeric columns.
    figsize : tuple, default (14, 4)
        Size per subplot row.
    bins : int, default 30
    """
    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    n = len(columns)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize[0], figsize[1] * nrows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(columns):
        sns.histplot(df[col].dropna(), bins=bins, kde=True, ax=axes[i], color="steelblue")
        axes[i].set_title(f"Distribution of {col}", fontsize=11)
        axes[i].set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(
    df: pd.DataFrame,
    *,
    figsize: tuple[int, int] = (10, 8),
    annot: bool = True,
    cmap: str = "coolwarm",
) -> None:
    """Plot a heatmap of the correlation matrix for numeric columns."""
    corr = df.select_dtypes(include="number").corr()

    plt.figure(figsize=figsize)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=annot, fmt=".2f", cmap=cmap,
                center=0, square=True, linewidths=0.5)
    plt.title("Correlation Matrix", fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_boxplots(
    df: pd.DataFrame,
    columns: Optional[list[str]] = None,
    *,
    figsize: tuple[int, int] = (14, 4),
) -> None:
    """Plot boxplots for numeric columns to identify outliers."""
    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    n = len(columns)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize[0], figsize[1] * nrows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(columns):
        sns.boxplot(x=df[col].dropna(), ax=axes[i], color="lightcoral")
        axes[i].set_title(f"Boxplot: {col}", fontsize=11)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.show()


def detect_outliers_iqr(df: pd.DataFrame, column: str, factor: float = 1.5) -> pd.DataFrame:
    """Detect outliers using the IQR method.

    Parameters
    ----------
    df : pd.DataFrame
    column : str
    factor : float, default 1.5

    Returns
    -------
    pd.DataFrame
        Subset of rows identified as outliers.
    """
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr

    outliers = df[(df[column] < lower) | (df[column] > upper)]
    print(f"Outliers in '{column}': {len(outliers)} / {len(df)} "
          f"({len(outliers)/len(df)*100:.1f}%)  |  bounds: [{lower:.2f}, {upper:.2f}]")
    return outliers
