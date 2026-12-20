"""Deterministic Plotly auto-charting for query results.

``auto_build_chart`` inspects a pandas DataFrame's dtypes and returns a Plotly
figure (or ``None``) using fixed, documented rules. It never executes model
generated plotting code: the model only produces SQL, and charting is decided
entirely here from the result's shape.

Nothing about any particular dataset is hardcoded; columns are classified
purely from their dtypes and values.

Column kinds
------------
* ``datetime``  - datetime64 columns, object columns whose non-null values are
  all ``datetime.date``/``datetime.datetime``, and string columns whose
  non-null values *all* match a strict ISO-8601 date/timestamp pattern
  (``src.db`` serializes DuckDB dates that way). Arbitrary strings are never
  parsed as dates.
* ``numeric``   - numeric dtypes, excluding booleans.
* ``boolean``   - bool dtypes; usable as a category, never as a metric.
* ``categorical`` - string, object-of-strings and pandas categorical columns.
* ``other``     - anything else (timedelta, nested values, mixed objects);
  never charted.

A column with no non-null values is treated as ``other``.
"""

from __future__ import annotations

import datetime as _dt
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CHART_TYPES: tuple[str, ...] = ("Auto", "Bar", "Line", "Pie", "Scatter")
MAX_CATEGORIES = 25

# Validated categorical palette (slot order is fixed, never shuffled).
SERIES_COLOR = "#257de0"
CATEGORICAL_PALETTE = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
]

_ISO_DATE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}"
    r"(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
_ID_LIKE_RE = re.compile(r"(^id$|_id$|[a-z]Id$|^ID$)")

DATETIME, NUMERIC, BOOLEAN, CATEGORICAL, OTHER = (
    "datetime",
    "numeric",
    "boolean",
    "categorical",
    "other",
)


# --------------------------------------------------------------------------- #
# Column classification
# --------------------------------------------------------------------------- #


def normalize_chart_type(chart_type: str | None) -> str | None:
    """Return the canonical chart type name, or ``None`` if unsupported."""
    if chart_type is None:
        return "Auto"
    key = str(chart_type).strip().lower()
    for name in CHART_TYPES:
        if name.lower() == key:
            return name
    return None


def _is_categorical_dtype(dtype: object) -> bool:
    # pd.api.types.is_categorical_dtype was removed in pandas 3.
    return isinstance(dtype, pd.CategoricalDtype)


def _object_values_are(series: pd.Series, types: tuple[type, ...]) -> bool:
    values = series.dropna()
    return len(values) > 0 and all(isinstance(v, types) for v in values)


def _is_iso_datetime_strings(series: pd.Series) -> bool:
    values = series.dropna()
    if len(values) == 0 or not all(isinstance(v, str) for v in values):
        return False
    if not all(_ISO_DATE_RE.match(v) for v in values):
        return False
    try:
        pd.to_datetime(values, format="ISO8601")
    except (ValueError, TypeError, OverflowError):
        return False
    return True


def classify_column(series: pd.Series) -> str:
    """Classify one column as datetime/numeric/boolean/categorical/other."""
    if series.notna().sum() == 0:
        return OTHER
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_datetime64_dtype(dtype):
        return DATETIME
    if pd.api.types.is_numeric_dtype(dtype):
        if pd.api.types.is_complex_dtype(dtype):
            return OTHER
        return NUMERIC
    if _is_categorical_dtype(dtype):
        return CATEGORICAL
    if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
        # datetime.datetime is a subclass of datetime.date.
        if _object_values_are(series, (_dt.date,)):
            return DATETIME
        if _object_values_are(series, (bool,)):
            return BOOLEAN
        if _is_iso_datetime_strings(series):
            return DATETIME
        if _object_values_are(series, (str,)):
            return CATEGORICAL
    return OTHER


def classify_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map each column name to its kind, preserving column order."""
    return {str(col): classify_column(df[col]) for col in df.columns}


def _prefer_non_id(columns: list[str]) -> list[str]:
    """Order metric candidates so ID-like columns come last (stable)."""
    return [c for c in columns if not _ID_LIKE_RE.search(c)] + [
        c for c in columns if _ID_LIKE_RE.search(c)
    ]


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #


def _as_plot_frame(df: pd.DataFrame, x: str, y: str, kinds: dict[str, str]) -> pd.DataFrame:
    """Copy the two plotted columns, coercing datetime-like x to datetime64."""
    data = pd.DataFrame({x: df[x].copy(), y: df[y].copy()}) if x != y else df[[x]].copy()
    if kinds[x] == DATETIME and not pd.api.types.is_datetime64_any_dtype(data[x].dtype):
        values = data[x]
        if _object_values_are(values, (str,)):
            data[x] = pd.to_datetime(values, format="ISO8601")
        else:
            data[x] = pd.to_datetime(values)
    data[y] = pd.to_numeric(data[y], errors="coerce")
    return data.dropna(subset=[x, y])


def _aggregate_desc(data: pd.DataFrame, x: str, y: str, limit: int) -> pd.DataFrame:
    """Sum duplicate x values, sort by metric descending (ties by x), take top N."""
    grouped = (
        data.groupby(x, sort=True, dropna=True, observed=True)[y].sum().reset_index()
    )
    grouped = grouped.sort_values(y, ascending=False, kind="mergesort")
    return grouped.head(limit).reset_index(drop=True)


def _aggregate_ordered(data: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Sum duplicate x values and sort ascending by x."""
    grouped = data.groupby(x, sort=True, dropna=True, observed=True)[y].sum().reset_index()
    return grouped.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Column selection
# --------------------------------------------------------------------------- #


def _pick(requested: str | None, candidates: list[str], exclude: str | None = None) -> str | None:
    """Use ``requested`` if it is a valid candidate, else the first valid fallback."""
    pool = [c for c in candidates if c != exclude]
    if requested is not None and requested in pool:
        return requested
    return pool[0] if pool else None


def _pick_xy(
    x_col: str | None,
    y_col: str | None,
    x_candidates: list[str],
    y_candidates: list[str],
) -> tuple[str | None, str | None]:
    """Pick x and y honoring valid user choices; never return x == y."""
    x_ok = x_col in x_candidates
    y_ok = y_col in y_candidates and y_col != (x_col if x_ok else None)
    if x_ok:
        x = x_col
        y = y_col if y_ok else _pick(None, y_candidates, exclude=x)
    elif y_ok:
        y = y_col
        x = _pick(None, x_candidates, exclude=y)
    else:
        x = _pick(None, x_candidates)
        y = _pick(None, y_candidates, exclude=x)
    if x is None or y is None or x == y:
        return None, None
    return x, y


# --------------------------------------------------------------------------- #
# Figure builders
# --------------------------------------------------------------------------- #


def _style(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        margin=dict(l=8, r=8, t=48, b=8),
        showlegend=False,
        hovermode="closest",
    )
    return fig


def _bar(data: pd.DataFrame, x: str, y: str) -> go.Figure:
    data = data.copy()
    if pd.api.types.is_datetime64_any_dtype(data[x].dtype):
        # Label dates as text so the axis keeps metric-descending order.
        stamps = data[x]
        fmt = "%Y-%m-%d" if (stamps == stamps.dt.normalize()).all() else "%Y-%m-%d %H:%M:%S"
        data[x] = stamps.dt.strftime(fmt)
    data[x] = data[x].astype(str)
    fig = px.bar(data, x=x, y=y, title=f"{y} by {x}", color_discrete_sequence=[SERIES_COLOR])
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(data[x]))
    return _style(fig)


def _line(data: pd.DataFrame, x: str, y: str) -> go.Figure:
    fig = px.line(
        data, x=x, y=y, title=f"{y} over {x}", markers=len(data) <= 50,
        color_discrete_sequence=[SERIES_COLOR],
    )
    fig.update_traces(line=dict(width=2))
    return _style(fig)


def _pie(data: pd.DataFrame, x: str, y: str) -> go.Figure:
    fig = px.pie(
        data, names=x, values=y, title=f"{y} by {x}",
        color_discrete_sequence=CATEGORICAL_PALETTE,
    )
    fig.update_traces(sort=False, textposition="inside", marker=dict(line=dict(color="white", width=2)))
    fig.update_layout(margin=dict(l=8, r=8, t=48, b=8), showlegend=True)
    return fig


def _scatter(data: pd.DataFrame, x: str, y: str) -> go.Figure:
    fig = px.scatter(data, x=x, y=y, title=f"{y} vs {x}", color_discrete_sequence=[SERIES_COLOR])
    fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1)))
    return _style(fig)


def _build_bar(df, kinds, x_col, y_col, numeric):
    x_cands = [c for c, k in kinds.items() if k in (CATEGORICAL, BOOLEAN, DATETIME)]
    x, y = _pick_xy(x_col, y_col, x_cands, numeric)
    if x is None:
        return None
    data = _aggregate_desc(_as_plot_frame(df, x, y, kinds), x, y, MAX_CATEGORIES)
    return _bar(data, x, y) if len(data) else None


def _build_line(df, kinds, x_col, y_col, numeric):
    dates = [c for c, k in kinds.items() if k == DATETIME]
    x_cands = dates + [c for c in df.columns.astype(str) if kinds[c] == NUMERIC]
    if x_col is None and dates:
        x_cands = dates  # default to a time axis when one exists
    x, y = _pick_xy(x_col, y_col, x_cands, numeric)
    if x is None:
        return None
    data = _aggregate_ordered(_as_plot_frame(df, x, y, kinds), x, y)
    return _line(data, x, y) if len(data) >= 2 else None


def _build_pie(df, kinds, x_col, y_col, numeric):
    x_cands = [c for c, k in kinds.items() if k in (CATEGORICAL, BOOLEAN)]
    x, y = _pick_xy(x_col, y_col, x_cands, numeric)
    if x is None:
        return None
    data = _as_plot_frame(df, x, y, kinds)
    data = _aggregate_desc(data, x, y, len(data) or 1)
    data = data[data[y] > 0].head(MAX_CATEGORIES).reset_index(drop=True)
    return _pie(data, x, y) if len(data) else None


def _build_scatter(df, kinds, x_col, y_col, numeric_in_order):
    x, y = _pick_xy(x_col, y_col, numeric_in_order, numeric_in_order)
    if x is None:
        return None
    data = _as_plot_frame(df, x, y, kinds)
    return _scatter(data, x, y) if len(data) else None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def auto_build_chart(
    df: pd.DataFrame | None,
    chart_type: str = "Auto",
    x_col: str | None = None,
    y_col: str | None = None,
) -> go.Figure | None:
    """Build a Plotly figure for a query result, or return ``None``.

    ``chart_type`` is one of Auto, Bar, Line, Pie, Scatter (case-insensitive).
    ``x_col``/``y_col`` are honored when valid for the chosen chart type;
    otherwise a deterministic fallback column is used, and ``None`` is returned
    if no compatible columns exist. The input DataFrame is never mutated.
    """
    kind = normalize_chart_type(chart_type)
    if kind is None or not isinstance(df, pd.DataFrame):
        return None
    if df.empty or len(df) < 2 or len(df.columns) == 0:
        return None
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    df = df.rename(columns=str)

    x_col = None if x_col in (None, "", "None") else str(x_col)
    y_col = None if y_col in (None, "", "None") else str(y_col)

    kinds = classify_columns(df)
    numeric_in_order = [c for c, k in kinds.items() if k == NUMERIC]
    if not numeric_in_order:
        return None
    metrics = _prefer_non_id(numeric_in_order)

    try:
        if kind == "Bar":
            return _build_bar(df, kinds, x_col, y_col, metrics)
        if kind == "Line":
            return _build_line(df, kinds, x_col, y_col, metrics)
        if kind == "Pie":
            return _build_pie(df, kinds, x_col, y_col, metrics)
        if kind == "Scatter":
            return _build_scatter(df, kinds, x_col, y_col, numeric_in_order)

        # Auto
        has_date = any(k == DATETIME for k in kinds.values())
        has_cat = any(k in (CATEGORICAL, BOOLEAN) for k in kinds.values())
        if has_date:
            fig = _build_line(df, kinds, None, None, metrics)
            if fig is not None:
                return fig
        if has_cat:
            fig = _build_bar(
                df, {c: k for c, k in kinds.items() if k != DATETIME}, None, None, metrics
            )
            if fig is not None:
                return fig
        if not has_date and not has_cat and len(numeric_in_order) >= 2:
            return _build_scatter(df, kinds, None, None, numeric_in_order)
        return None
    except (ValueError, TypeError, KeyError, OverflowError):
        return None
