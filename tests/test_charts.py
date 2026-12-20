"""Unit tests for src.charts (deterministic Plotly auto-charting).

All data here is synthetic; nothing depends on the bundled sample dataset.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.charts import (  # noqa: E402
    BOOLEAN,
    CATEGORICAL,
    DATETIME,
    NUMERIC,
    OTHER,
    auto_build_chart,
    classify_column,
    normalize_chart_type,
)


def trace_type(fig) -> str:
    assert fig is not None, "expected a figure"
    assert len(fig.data) == 1
    return fig.data[0].type


def xs(fig) -> list:
    return list(fig.data[0].x)


def ys(fig) -> list:
    return list(fig.data[0].y)


@pytest.fixture
def dated():
    return pd.DataFrame(
        {
            "day": pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]),
            "amount": [30.0, 10.0, 20.0],
        }
    )


@pytest.fixture
def categories():
    return pd.DataFrame({"label": ["a", "b", "c", "d"], "total": [5, 40, 15, 25]})


@pytest.fixture
def numeric_pair():
    return pd.DataFrame({"width": [1.0, 2.0, 3.0, 4.0], "height": [2.0, 4.1, 5.9, 8.2]})


# --------------------------------------------------------------- classification


def test_classify_columns():
    assert classify_column(pd.Series([1, 2])) == NUMERIC
    assert classify_column(pd.Series([1.5, None])) == NUMERIC
    assert classify_column(pd.Series([True, False])) == BOOLEAN
    assert classify_column(pd.Series(["x", "y"])) == CATEGORICAL
    assert classify_column(pd.Series(["x", "y"], dtype="category")) == CATEGORICAL
    assert classify_column(pd.Series(pd.to_datetime(["2024-01-01"]))) == DATETIME
    assert classify_column(pd.Series([dt.date(2024, 1, 1), dt.date(2024, 1, 2)], dtype=object)) == DATETIME
    assert classify_column(pd.Series([dt.datetime(2024, 1, 1, 5)], dtype=object)) == DATETIME
    assert classify_column(pd.Series(["2024-01-01", "2024-02-01T10:30:00"])) == DATETIME
    assert classify_column(pd.Series([None, None])) == OTHER
    assert classify_column(pd.Series([[1], [2]])) == OTHER
    assert classify_column(pd.Series(pd.to_timedelta([1, 2], unit="s"))) == OTHER


def test_arbitrary_strings_are_not_parsed_as_dates():
    assert classify_column(pd.Series(["Jan 5", "Feb 6"])) == CATEGORICAL
    assert classify_column(pd.Series(["2024-01-01", "hello"])) == CATEGORICAL
    assert classify_column(pd.Series(["2024-13-45", "2024-01-01"])) == CATEGORICAL
    assert classify_column(pd.Series(["20240101", "20240102"])) == CATEGORICAL


def test_normalize_chart_type():
    assert normalize_chart_type("bar") == "Bar"
    assert normalize_chart_type("  PIE ") == "Pie"
    assert normalize_chart_type(None) == "Auto"
    assert normalize_chart_type("heatmap") is None


# ---------------------------------------------------------------------- auto


def test_date_plus_numeric_creates_sorted_line(dated):
    fig = auto_build_chart(dated)
    assert trace_type(fig) == "scatter"
    assert fig.data[0].mode and "lines" in fig.data[0].mode
    assert [pd.Timestamp(v) for v in xs(fig)] == sorted(pd.Timestamp(v) for v in xs(fig))
    assert ys(fig) == [10.0, 20.0, 30.0]


def test_iso_date_strings_create_line():
    df = pd.DataFrame({"month": ["2024-03-01", "2024-01-01", "2024-02-01"], "n": [3, 1, 2]})
    fig = auto_build_chart(df)
    assert "lines" in fig.data[0].mode
    assert ys(fig) == [1, 2, 3]


def test_python_date_objects_create_line():
    df = pd.DataFrame(
        {"d": [dt.date(2024, 1, 2), dt.date(2024, 1, 1)], "v": [2, 1]}
    ).astype({"d": object})
    fig = auto_build_chart(df)
    assert "lines" in fig.data[0].mode
    assert ys(fig) == [1, 2]


def test_category_plus_numeric_creates_bar(categories):
    assert trace_type(auto_build_chart(categories)) == "bar"


def test_bar_sorted_descending(categories):
    fig = auto_build_chart(categories)
    assert ys(fig) == [40, 25, 15, 5]
    assert xs(fig) == ["b", "d", "c", "a"]


def test_bar_aggregates_duplicate_categories():
    df = pd.DataFrame({"k": ["a", "b", "a", "c"], "v": [1, 5, 10, 2]})
    fig = auto_build_chart(df, "Bar")
    assert xs(fig) == ["a", "b", "c"]
    assert ys(fig) == [11, 5, 2]


def test_bar_capped_at_25_rows():
    df = pd.DataFrame({"name": [f"n{i:02d}" for i in range(40)], "score": list(range(40))})
    fig = auto_build_chart(df)
    assert len(xs(fig)) == 25
    assert ys(fig)[0] == 39
    assert ys(fig)[-1] == 15


def test_bar_prefers_metric_over_id_column():
    df = pd.DataFrame({"customer_id": [1, 2, 3], "name": ["x", "y", "z"], "spend": [5.0, 9.0, 1.0]})
    fig = auto_build_chart(df)
    assert fig.layout.yaxis.title.text == "spend"


def test_two_numeric_columns_create_scatter(numeric_pair):
    fig = auto_build_chart(numeric_pair)
    assert trace_type(fig) == "scatter"
    assert fig.data[0].mode == "markers"
    assert xs(fig) == [1.0, 2.0, 3.0, 4.0]


# ------------------------------------------------------------------ overrides


def test_manual_bar(dated):
    fig = auto_build_chart(dated, "Bar")
    assert trace_type(fig) == "bar"
    assert ys(fig) == [30.0, 20.0, 10.0]
    assert xs(fig) == ["2024-01-03", "2024-01-02", "2024-01-01"]


def test_manual_line_on_categories_falls_back_to_none(categories):
    # No ordered x (date or numeric other than the metric) exists.
    assert auto_build_chart(categories, "Line") is None


def test_manual_line_with_numeric_x(numeric_pair):
    df = numeric_pair.iloc[::-1]
    fig = auto_build_chart(df, "line", x_col="width", y_col="height")
    assert "lines" in fig.data[0].mode
    assert xs(fig) == [1.0, 2.0, 3.0, 4.0]


def test_manual_pie(categories):
    fig = auto_build_chart(categories, "PIE")
    assert trace_type(fig) == "pie"
    assert list(fig.data[0].labels) == ["b", "d", "c", "a"]
    assert list(fig.data[0].values) == [40, 25, 15, 5]


def test_pie_capped_at_25_slices():
    df = pd.DataFrame({"k": [f"k{i}" for i in range(30)], "v": range(1, 31)})
    fig = auto_build_chart(df, "Pie")
    assert len(fig.data[0].labels) == 25


def test_manual_scatter_with_selected_columns():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [9, 8, 7]})
    fig = auto_build_chart(df, "Scatter", x_col="c", y_col="a")
    assert xs(fig) == [9, 8, 7]
    assert ys(fig) == [1, 2, 3]


def test_scatter_requires_two_numeric(categories):
    assert auto_build_chart(categories, "Scatter") is None


def test_manual_overrides_respect_valid_selection():
    df = pd.DataFrame(
        {"region": ["n", "s", "n"], "team": ["x", "x", "y"], "units": [1, 2, 3], "revenue": [10, 20, 30]}
    )
    fig = auto_build_chart(df, "Bar", x_col="team", y_col="units")
    assert xs(fig) == ["x", "y"]
    assert ys(fig) == [3, 3]


# ------------------------------------------------------------- safe failures


def test_invalid_column_selections_fall_back(categories):
    fig = auto_build_chart(categories, "Bar", x_col="nope", y_col="also_nope")
    assert trace_type(fig) == "bar"
    assert ys(fig) == [40, 25, 15, 5]


def test_incompatible_selection_falls_back(categories):
    # y must be numeric; a string column is ignored in favor of the metric.
    fig = auto_build_chart(categories, "Bar", x_col="label", y_col="label")
    assert ys(fig) == [40, 25, 15, 5]


def test_unknown_chart_type_returns_none(categories):
    assert auto_build_chart(categories, "heatmap") is None


@pytest.mark.parametrize("chart", ["Auto", "Bar", "Line", "Pie", "Scatter"])
def test_empty_dataframe_returns_none(chart):
    assert auto_build_chart(pd.DataFrame(), chart) is None
    assert auto_build_chart(pd.DataFrame({"a": [], "b": []}), chart) is None


@pytest.mark.parametrize("chart", ["Auto", "Bar", "Line", "Pie", "Scatter"])
def test_scalar_and_non_numeric_return_none(chart):
    assert auto_build_chart(pd.DataFrame({"count": [42]}), chart) is None
    assert auto_build_chart(pd.DataFrame({"k": ["a"], "v": [1]}), chart) is None
    assert auto_build_chart(pd.DataFrame({"a": ["x", "y"], "b": ["p", "q"]}), chart) is None
    assert auto_build_chart(pd.DataFrame({"only": [1, 2, 3]}), chart) is None


def test_none_and_unsupported_inputs_return_none():
    assert auto_build_chart(None) is None
    df = pd.DataFrame({"blob": [[1], [2]], "v": [1, 2]})
    assert auto_build_chart(df) is None


@pytest.mark.parametrize("chart", ["Auto", "Bar", "Line", "Pie", "Scatter"])
def test_input_dataframe_not_mutated(chart):
    df = pd.DataFrame(
        {
            "when": ["2024-02-01", "2024-01-01", "2024-01-01"],
            "label": ["b", "a", "a"],
            "x": [3, 1, 2],
            "y": [30.0, 10.0, 20.0],
        }
    )
    before = df.copy(deep=True)
    dtypes = df.dtypes.copy()
    auto_build_chart(df, chart)
    auto_build_chart(df, chart, x_col="label", y_col="y")
    pd.testing.assert_frame_equal(df, before)
    assert (df.dtypes == dtypes).all()
