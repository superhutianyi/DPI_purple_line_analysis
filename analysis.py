"""Core data parsing, Purple Line engagement analysis, Civic Power benchmarks, and plotting."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from datetime import date
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from statsmodels.nonparametric.smoothers_lowess import lowess


DATE_FORMATS = ["%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%d-%b-%Y", "%d/%m/%Y"]

COLORS = {
    "low": "#B8B8B8",
    "medium": "#4682B4",
    "high": "#800080",
}

# Benchmarks from: Civic Power (2025), "Sources of Power: Organizing Findings" (13 IPOs)
REPORT_BENCHMARKS = {
    "ipo_count": 13,
    "ipo_total_unique": 24563,
    "ipo_low_pct": 67.0,
    "ipo_med_pct": 23.0,
    "ipo_high_pct": 9.2,
    "min_power_threshold": 50,
    "local_win_low": 80,
    "local_win_high": 100,
    "local_base_multiplier": 2.0,
    "state_win_low": 200,
    "state_win_high": 700,
    "state_base_multiplier": 3.0,
}


@dataclass
class AnalysisConfig:
    """Parameters controlling Purple Line engagement analysis."""

    id_col: str
    date_col: str
    event_type_col: str | None = None
    high_threshold: int = 5
    medium_min: int = 2
    smooth_span: float = 0.3
    date_start: date | None = None
    date_end: date | None = None
    show_raw_line: bool = False


@dataclass
class AnalysisResult:
    """Outputs of a Purple Line analysis run."""

    full_table: pd.DataFrame
    leaders_table: pd.DataFrame
    cumulative_df: pd.DataFrame
    end_points: pd.DataFrame
    event_type_table: pd.DataFrame | None
    summary: dict[str, Any]
    plotly_fig: go.Figure
    levels_order: list[str]
    level_colors: dict[str, str]


def load_uploaded_file(
    file_bytes: bytes,
    filename: str,
    skip_rows: int = 0,
    separator: str = ",",
) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a DataFrame."""
    lower = filename.lower()
    buffer = io.BytesIO(file_bytes)
    if lower.endswith(".csv"):
        return pd.read_csv(buffer, skiprows=skip_rows, sep=separator)
    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer, skiprows=skip_rows)
    raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")


def parse_date_flexibly(series: pd.Series) -> pd.Series:
    """Parse dates flexibly, mirroring the original R Shiny logic."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce").dt.normalize()

    as_str = series.astype(str).str.strip()
    is_missing = (
        series.isna()
        | (as_str == "")
        | (as_str.str.lower() == "nan")
        | (as_str.str.lower() == "nat")
    )

    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(as_str.where(~is_missing), format=fmt, errors="coerce")
        if parsed[~is_missing].notna().all() and (~is_missing).any():
            return parsed.dt.normalize()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(series, errors="coerce")
    return parsed.dt.normalize()


def detect_event_type_column(df: pd.DataFrame, exclude_cols: set[str]) -> str | None:
    """Detect an optional event type / activity category column if present."""
    type_keywords = [
        "event_type", "eventtype", "activity_type", "activity", "event_category",
        "category", "event_name", "type", "program", "tactic",
    ]
    best_col: str | None = None
    best_score = 0.0
    sample = df.head(min(len(df), 200))

    for col in df.columns:
        col_str = str(col)
        if col_str in exclude_cols:
            continue
        col_lower = col_str.lower().replace(" ", "_")
        score = 0.0
        for idx, kw in enumerate(type_keywords):
            if col_lower == kw:
                score += 10.0 - idx * 0.2
                break
            if kw in col_lower:
                score += 5.0 - idx * 0.1
                break
        if score <= 0:
            continue
        non_null = sample[col].dropna()
        if len(non_null) > 0:
            n_uniq = non_null.nunique()
            if 2 <= n_uniq <= 40:
                score += 3.0
        if score > best_score:
            best_score = score
            best_col = col_str
    return best_col


def auto_detect_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    """Guess the person ID column and event date column from column names and sample values."""
    cols = list(df.columns)
    if len(cols) == 0:
        raise ValueError("Uploaded dataset has no columns.")
    if len(cols) == 1:
        return str(cols[0]), str(cols[0]), "Only one column found in file."

    id_keywords = [
        "person_id", "personid", "participant_id", "member_id", "voter_id",
        "vanid", "user_id", "contact_id", "id", "person", "participant",
        "member", "email", "phone", "name", "attendee",
    ]
    date_keywords = [
        "event_date", "eventdate", "date", "attended_at", "attendance_date",
        "participation_date", "timestamp", "time", "day", "created",
    ]

    sample = df.head(min(len(df), 200))

    date_scores: dict[str, float] = {}
    for col in cols:
        col_str = str(col)
        col_lower = col_str.lower().replace(" ", "_")
        score = 0.0
        for idx, kw in enumerate(date_keywords):
            if col_lower == kw:
                score += 10.0 - idx * 0.2
                break
            if kw in col_lower:
                score += 5.0 - idx * 0.1
                break

        parsed = parse_date_flexibly(sample[col])
        valid_ratio = float(parsed.notna().mean()) if len(sample) > 0 else 0.0
        score += valid_ratio * 8.0
        if pd.api.types.is_numeric_dtype(sample[col]):
            score -= 6.0
        date_scores[col_str] = score

    best_date_col = max(date_scores, key=date_scores.get)

    id_scores: dict[str, float] = {}
    for col in cols:
        col_str = str(col)
        if col_str == best_date_col and len(cols) > 1:
            continue
        col_lower = col_str.lower().replace(" ", "_")
        score = 0.0
        for idx, kw in enumerate(id_keywords):
            if col_lower == kw:
                score += 10.0 - idx * 0.2
                break
            if kw in col_lower:
                score += 5.0 - idx * 0.1
                break

        non_null = sample[col].dropna()
        if len(non_null) > 0:
            unique_ratio = non_null.nunique() / len(non_null)
            if 0.05 <= unique_ratio <= 0.99:
                score += 2.0
            score += float(sample[col].notna().mean()) * 2.0
        id_scores[col_str] = score

    best_id_col = max(id_scores, key=id_scores.get) if id_scores else str(cols[0])
    note = (
        f"Auto-detected ID column `{best_id_col}` and Event Date column `{best_date_col}`."
    )
    return best_id_col, best_date_col, note


def _compute_loess(dates: pd.Series, values: pd.Series, span: float) -> np.ndarray:
    """Compute LOESS smoothed values matching ggplot2::geom_smooth(method='loess', span=...)."""
    n = len(values)
    if n < 4:
        return values.to_numpy(dtype=float)

    x_num = mdates.date2num(pd.to_datetime(dates))
    y_num = values.to_numpy(dtype=float)

    effective_span = max(float(span), min(1.0, 4.0 / n))
    smoothed = lowess(y_num, x_num, frac=effective_span, it=0, return_sorted=False)
    return np.clip(smoothed, 0.0, None)


def _evaluate_power_benchmarks(
    high_count: int,
    med_count: int,
    low_count: int,
    total_unique: int,
    high_leaders_first_dates: pd.Series,
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
) -> dict[str, Any]:
    """Compute Civic Power Report benchmarks: governing readiness, base ratio, and growth pattern."""
    broader_base = low_count + med_count
    base_to_leader_ratio = round(broader_base / high_count, 2) if high_count > 0 else None

    if high_count < REPORT_BENCHMARKS["min_power_threshold"]:
        power_tier = "Below 50-Leader Threshold"
        power_note = (
            f"Currently at {high_count:,} Purple Line leaders, below the 50-leader minimum "
            "observed among groups winning local or state policy campaigns."
        )
    elif high_count < REPORT_BENCHMARKS["local_win_low"]:
        power_tier = "Approaching Local Influence (50–79)"
        power_note = (
            f"Passed the 50-leader floor ({high_count:,} leaders). Growing to 80–100+ leaders "
            "aligns with the threshold observed for consistent local issue wins."
        )
    elif high_count < REPORT_BENCHMARKS["state_win_low"]:
        power_tier = "Local Influence Range (80–199)"
        ratio_ok = (base_to_leader_ratio or 0) >= REPORT_BENCHMARKS["local_base_multiplier"]
        power_note = (
            f"Meets the 80–100+ committed leaders benchmark for local wins ({high_count:,} leaders), "
            f"with a {base_to_leader_ratio}x broader base "
            f"({'meets' if ratio_ok else 'below'} the 2x local base benchmark)."
        )
    else:
        power_tier = "Statewide Influence Range (200+)"
        ratio_ok = (base_to_leader_ratio or 0) >= REPORT_BENCHMARKS["state_base_multiplier"]
        power_note = (
            f"Meets the 200–700+ committed leaders benchmark for statewide issue wins ({high_count:,} leaders), "
            f"with a {base_to_leader_ratio}x broader base "
            f"({'meets' if ratio_ok else 'below'} the 3x statewide base benchmark)."
        )

    # Retention & conversion metrics compared to 13-IPO baseline
    absorption_rate = round((med_count + high_count) / total_unique * 100, 1) if total_unique else 0.0
    leader_conversion_from_repeat = (
        round(high_count / (med_count + high_count) * 100, 1)
        if (med_count + high_count) > 0
        else 0.0
    )
    reengage_10pct = max(1, round(low_count * 0.10)) if low_count > 0 else 0

    # Curve timing diagnostic: Org A (steady build) vs Org B (late surge / sandcastle risk)
    span_days = max(1, (max_date - min_date).days)
    midpoint = min_date + pd.Timedelta(days=span_days / 2)
    late_cutoff = min_date + pd.Timedelta(days=span_days * 0.75)

    if len(high_leaders_first_dates) > 0:
        first_half_pct = round(float((high_leaders_first_dates <= midpoint).mean() * 100), 1)
        late_quarter_pct = round(float((high_leaders_first_dates >= late_cutoff).mean() * 100), 1)
        if first_half_pct >= 45.0:
            trajectory_pattern = "Steady Leadership Build (Org A Pattern)"
            trajectory_note = (
                f"{first_half_pct}% of Purple Line leaders first joined in the first half of the period, "
                "indicating steady year-round absorption rather than a last-minute spike."
            )
        elif late_quarter_pct >= 45.0:
            trajectory_pattern = "Late Surge / Absorption Risk (Org B Pattern)"
            trajectory_note = (
                f"{late_quarter_pct}% of Purple Line leaders joined in the final quarter of the period. "
                "Prioritize post-peak onboarding to avoid 'sandcastle' drop-off."
            )
        else:
            trajectory_pattern = "Mid-to-Late Acceleration"
            trajectory_note = (
                f"{first_half_pct}% of Purple Line leaders started in the first half and "
                f"{late_quarter_pct}% in the final quarter."
            )
    else:
        first_half_pct = 0.0
        late_quarter_pct = 0.0
        trajectory_pattern = "No High-Engagement Leaders Yet"
        trajectory_note = "No participants have reached the High threshold yet under current filters."

    return {
        "broader_base_count": int(broader_base),
        "base_to_leader_ratio": base_to_leader_ratio,
        "power_tier": power_tier,
        "power_note": power_note,
        "absorption_rate": absorption_rate,
        "leader_conversion_from_repeat": leader_conversion_from_repeat,
        "reengage_10pct_one_timers": int(reengage_10pct),
        "first_half_leaders_pct": first_half_pct,
        "late_quarter_leaders_pct": late_quarter_pct,
        "trajectory_pattern": trajectory_pattern,
        "trajectory_note": trajectory_note,
    }


def run_purple_line_analysis(df: pd.DataFrame, config: AnalysisConfig) -> AnalysisResult:
    """Run the Purple Line cumulative engagement analysis."""
    if config.id_col not in df.columns or config.date_col not in df.columns:
        raise ValueError("Selected ID or Date column does not exist in the uploaded file.")
    if config.high_threshold <= config.medium_min:
        raise ValueError("High engagement threshold must be greater than Medium minimum.")

    selected_cols = [config.id_col, config.date_col]
    has_event_type = (
        config.event_type_col is not None
        and config.event_type_col in df.columns
        and config.event_type_col not in selected_cols
    )
    if has_event_type:
        selected_cols.append(config.event_type_col)

    work = df[selected_cols].copy()
    work.columns = ["person_id", "event_date"] + (["event_type"] if has_event_type else [])

    work["person_id"] = work["person_id"].astype(str).str.strip()
    work.loc[work["person_id"].isin(["", "nan", "None", "NaN"]), "person_id"] = np.nan
    work["event_date"] = parse_date_flexibly(work["event_date"])

    raw_rows = len(work)
    work = work.dropna(subset=["person_id", "event_date"]).copy()
    valid_rows = len(work)

    if config.date_start is not None:
        work = work[work["event_date"] >= pd.Timestamp(config.date_start)]
    if config.date_end is not None:
        work = work[work["event_date"] <= pd.Timestamp(config.date_end)]

    if work.empty:
        raise ValueError(
            "No valid rows remain after parsing dates and applying the selected filters."
        )

    low_label = (
        "Low: Attended 1 event"
        if config.medium_min == 2
        else f"Low: Attended 1 to {config.medium_min - 1} events"
    )
    med_label = (
        f"Medium: Attended {config.medium_min} to {config.high_threshold - 1} events"
        if config.high_threshold - 1 > config.medium_min
        else f"Medium: Attended {config.medium_min} events"
    )
    high_label = f"High: Attended {config.high_threshold} or more events"

    levels_order = [low_label, med_label, high_label]
    level_colors = {
        low_label: COLORS["low"],
        med_label: COLORS["medium"],
        high_label: COLORS["high"],
    }

    # Sort chronologically so "first" event_type is well-defined
    work = work.sort_values("event_date")

    agg_spec: dict[str, tuple[str, str]] = {
        "total_participations": ("event_date", "size"),
        "first_event_date": ("event_date", "min"),
        "last_event_date": ("event_date", "max"),
    }
    if has_event_type:
        work["event_type"] = work["event_type"].fillna("Unknown").astype(str).str.strip()
        agg_spec["first_event_type"] = ("event_type", "first")

    participant_counts = work.groupby("person_id", as_index=False).agg(**agg_spec)

    def categorize(n_events: int) -> str:
        if n_events >= config.high_threshold:
            return high_label
        if n_events >= config.medium_min:
            return med_label
        return low_label

    participant_counts["engagement_level"] = participant_counts["total_participations"].apply(
        categorize
    )
    participant_counts["first_event_date_str"] = participant_counts["first_event_date"].dt.strftime(
        "%Y-%m-%d"
    )

    # Optional Entry Event Type retention ("stickiness") table
    event_type_table: pd.DataFrame | None = None
    if has_event_type and "first_event_type" in participant_counts.columns:
        et = participant_counts.copy()
        et["is_repeat"] = et["total_participations"] >= config.medium_min
        et["is_high"] = et["total_participations"] >= config.high_threshold
        event_type_table = (
            et.groupby("first_event_type", as_index=False)
            .agg(
                first_time_participants=("person_id", "count"),
                repeat_participants=("is_repeat", "sum"),
                purple_line_leaders=("is_high", "sum"),
            )
            .sort_values("first_time_participants", ascending=False)
        )
        event_type_table["repeat_rate_pct"] = (
            event_type_table["repeat_participants"]
            / event_type_table["first_time_participants"]
            * 100
        ).round(1)
        event_type_table["leader_conversion_pct"] = (
            event_type_table["purple_line_leaders"]
            / event_type_table["first_time_participants"]
            * 100
        ).round(1)

    grouped = (
        participant_counts.groupby(["first_event_date", "engagement_level"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("first_event_date")
    )
    grouped["cumulative_count"] = grouped.groupby("engagement_level")["count"].cumsum()

    max_date = grouped["first_event_date"].max()
    min_date = grouped["first_event_date"].min()

    filled_parts: list[pd.DataFrame] = []
    for level in levels_order:
        sub = grouped[grouped["engagement_level"] == level].copy()
        if sub.empty:
            continue
        start_d = sub["first_event_date"].min()
        full_dates = pd.date_range(start=start_d, end=max_date, freq="D")
        sub = (
            sub.set_index("first_event_date")
            .reindex(full_dates)
            .rename_axis("first_event_date")
            .reset_index()
        )
        sub["engagement_level"] = level
        sub["cumulative_count"] = sub["cumulative_count"].ffill()
        sub["smoothed_count"] = _compute_loess(
            sub["first_event_date"], sub["cumulative_count"], config.smooth_span
        )
        filled_parts.append(sub)

    cumulative_df = pd.concat(filled_parts, ignore_index=True)
    end_points = cumulative_df[cumulative_df["first_event_date"] == max_date].copy()

    leaders_df = participant_counts[participant_counts["engagement_level"] == high_label].copy()
    leaders_table = leaders_df.sort_values(
        ["total_participations", "first_event_date"], ascending=[False, True]
    ).reset_index(drop=True)

    total_unique = int(participant_counts["person_id"].nunique())
    level_breakdown = participant_counts["engagement_level"].value_counts().to_dict()
    high_count = int(level_breakdown.get(high_label, 0))
    med_count = int(level_breakdown.get(med_label, 0))
    low_count = int(level_breakdown.get(low_label, 0))

    benchmarks = _evaluate_power_benchmarks(
        high_count=high_count,
        med_count=med_count,
        low_count=low_count,
        total_unique=total_unique,
        high_leaders_first_dates=leaders_df["first_event_date"],
        min_date=min_date,
        max_date=max_date,
    )

    best_entry_pathway = None
    if event_type_table is not None and not event_type_table.empty:
        qualified = event_type_table[event_type_table["first_time_participants"] >= 5]
        target_et = qualified if not qualified.empty else event_type_table
        top_row = target_et.sort_values(
            ["leader_conversion_pct", "repeat_rate_pct"], ascending=False
        ).iloc[0]
        best_entry_pathway = {
            "event_type": str(top_row["first_event_type"]),
            "participants": int(top_row["first_time_participants"]),
            "repeat_rate_pct": float(top_row["repeat_rate_pct"]),
            "leader_conversion_pct": float(top_row["leader_conversion_pct"]),
        }

    summary = {
        "raw_rows": int(raw_rows),
        "valid_rows": int(valid_rows),
        "filtered_rows": int(len(work)),
        "total_unique_individuals": total_unique,
        "date_min": min_date.strftime("%Y-%m-%d"),
        "date_max": max_date.strftime("%Y-%m-%d"),
        "high_threshold": config.high_threshold,
        "medium_min": config.medium_min,
        "high_count": high_count,
        "medium_count": med_count,
        "low_count": low_count,
        "high_pct": round(high_count / total_unique * 100, 1) if total_unique else 0.0,
        "medium_pct": round(med_count / total_unique * 100, 1) if total_unique else 0.0,
        "low_pct": round(low_count / total_unique * 100, 1) if total_unique else 0.0,
        "avg_events_per_person": round(float(participant_counts["total_participations"].mean()), 2),
        "max_events_single_person": int(participant_counts["total_participations"].max()),
        "levels_order": levels_order,
        "best_entry_pathway": best_entry_pathway,
        **benchmarks,
    }

    fig = build_plotly_figure(
        cumulative_df=cumulative_df,
        end_points=end_points,
        levels_order=levels_order,
        level_colors=level_colors,
        summary=summary,
        high_label=high_label,
        show_raw_line=config.show_raw_line,
    )

    full_cols = ["person_id", "total_participations", "first_event_date_str", "engagement_level"]
    if has_event_type:
        full_cols.append("first_event_type")

    full_table_display = participant_counts[full_cols].rename(
        columns={"first_event_date_str": "first_event_date"}
    )
    leaders_display = leaders_table[full_cols].rename(
        columns={"first_event_date_str": "first_event_date"}
    )

    return AnalysisResult(
        full_table=full_table_display,
        leaders_table=leaders_display,
        cumulative_df=cumulative_df,
        end_points=end_points,
        event_type_table=event_type_table,
        summary=summary,
        plotly_fig=fig,
        levels_order=levels_order,
        level_colors=level_colors,
    )


def build_plotly_figure(
    cumulative_df: pd.DataFrame,
    end_points: pd.DataFrame,
    levels_order: list[str],
    level_colors: dict[str, str],
    summary: dict[str, Any],
    high_label: str,
    show_raw_line: bool = False,
) -> go.Figure:
    """Build an interactive Plotly figure for the Purple Line chart."""
    fig = go.Figure()

    for level in levels_order:
        sub = cumulative_df[cumulative_df["engagement_level"] == level]
        if sub.empty:
            continue
        color = level_colors[level]
        width = 3.5 if level == high_label else 2.5

        if show_raw_line:
            fig.add_trace(
                go.Scatter(
                    x=sub["first_event_date"],
                    y=sub["cumulative_count"],
                    mode="lines",
                    name=f"{level} (exact)",
                    line=dict(color=color, width=1.2, dash="dot"),
                    opacity=0.55,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=sub["first_event_date"],
                y=sub["smoothed_count"],
                customdata=sub["cumulative_count"],
                mode="lines",
                name=level,
                line=dict(color=color, width=width),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "Date: %{x|%Y-%m-%d}<br>"
                    "Actual Cumulative: %{customdata:,.0f}<br>"
                    "Smoothed Trend: %{y:,.1f}<extra></extra>"
                ),
            )
        )

    for _, row in end_points.iterrows():
        level = row["engagement_level"]
        color = level_colors.get(level, "#333333")
        val = int(row["cumulative_count"])
        y_pos = float(row["smoothed_count"])
        fig.add_annotation(
            x=row["first_event_date"],
            y=y_pos,
            text=f"<b>{val:,}</b>",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(color=color, size=12),
        )

    y_max = max(
        float(cumulative_df["cumulative_count"].max()),
        float(cumulative_df["smoothed_count"].max()),
    )

    fig.update_layout(
        title=dict(
            text=(
                "Cumulative Unique Participants Over Time<br>"
                f"<sup style='color:#555'>{summary['total_unique_individuals']:,} unique individuals "
                f"participated from {summary['date_min']} to {summary['date_max']}</sup>"
            ),
            x=0.02,
        ),
        xaxis_title=None,
        yaxis_title="Cumulative Unique Count",
        yaxis=dict(range=[0, y_max * 1.08], gridcolor="#EAEAEA"),
        xaxis=dict(gridcolor="#EAEAEA", tickangle=-35),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            title=None,
        ),
        margin=dict(l=55, r=60, t=95, b=55),
        height=520,
        hovermode="x unified",
    )
    fig.update_xaxes(showline=True, linewidth=1, linecolor="#222222", mirror=True)
    fig.update_yaxes(showline=True, linewidth=1, linecolor="#222222", mirror=True)
    return fig


def render_matplotlib_png(result: AnalysisResult, dpi: int = 400) -> bytes:
    """Render a publication-ready static PNG (matching the original ggplot2 400 DPI output)."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    high_label = result.levels_order[-1]
    for level in result.levels_order:
        sub = result.cumulative_df[result.cumulative_df["engagement_level"] == level]
        if sub.empty:
            continue
        lw = 2.4 if level == high_label else 1.8
        ax.plot(
            sub["first_event_date"],
            sub["smoothed_count"],
            label=level,
            color=result.level_colors[level],
            linewidth=lw,
        )

    for _, row in result.end_points.iterrows():
        level = row["engagement_level"]
        va = "top" if level == high_label else "bottom"
        ax.annotate(
            f"{int(row['cumulative_count']):,}",
            xy=(row["first_event_date"], row["smoothed_count"]),
            xytext=(-4, -4 if va == "top" else 4),
            textcoords="offset points",
            ha="right",
            va=va,
            fontsize=9,
            fontweight="bold",
            color=result.level_colors[level],
        )

    y_max = max(
        float(result.cumulative_df["cumulative_count"].max()),
        float(result.cumulative_df["smoothed_count"].max()),
    )
    ax.set_ylim(0, y_max * 1.07)
    ax.set_ylabel("Cumulative Unique Count", fontsize=10)
    ax.set_title(
        "Cumulative Unique Participants Over Time\n"
        f"{result.summary['total_unique_individuals']:,} unique individuals participated "
        f"in {result.summary['date_min']} to {result.summary['date_max']}",
        loc="left",
        fontsize=12,
        pad=26,
    )
    ax.grid(True, color="#E6E6E6", linewidth=0.7)
    ax.tick_params(axis="x", rotation=45)
    for spine in ax.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(1.0)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
