"""DPI Purple Line Analysis Agent — Streamlit Web Application."""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from agent import build_html_report, run_agent_turn
from analysis import (
    REPORT_BENCHMARKS,
    AnalysisConfig,
    auto_detect_columns,
    detect_event_type_column,
    load_uploaded_file,
    render_matplotlib_png,
    run_purple_line_analysis,
)

ASSETS_DIR = Path(__file__).parent / "assets"
LOGO_PATH = ASSETS_DIR / "dpi_logo.png"

st.set_page_config(
    page_title="DPI Purple Line Analysis Agent",
    page_icon="🟣",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_secret(name: str, default: str = "") -> str:
    """Safely read a secret from Streamlit secrets or environment variables."""
    env_val = os.getenv(name, "")
    if env_val:
        return env_val
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def _check_password_gate() -> bool:
    """Optional password protection when APP_PASSWORD is configured."""
    expected = _get_secret("APP_PASSWORD")
    if not expected:
        return True
    if st.session_state.get("authenticated"):
        return True

    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=180)
    st.title("DPI Purple Line Analysis Agent")
    st.info("This app is protected for workshop / team access.")
    pwd = st.text_input("Access Password", type="password")
    if st.button("Enter", type="primary"):
        if pwd == expected:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password. Please try again.")
    return False


def _generate_demo_dataset() -> pd.DataFrame:
    """Create a realistic synthetic event participation dataset grounded in Civic Power patterns."""
    rng = np.random.default_rng(42)
    n_people = 360
    person_ids = [f"DPI-{1000 + i}" for i in range(n_people)]

    # Entry event types: organizing pathways convert at higher rates than one-off mobilizing
    entry_types = rng.choice(
        ["Chapter Meeting", "Leadership Training", "Canvass", "Phonebank", "Community Rally"],
        size=n_people,
        p=[0.20, 0.16, 0.28, 0.22, 0.14],
    )
    start_ts = pd.Timestamp("2025-01-05")
    rows = []

    for pid, first_type in zip(person_ids, entry_types):
        if first_type in ("Chapter Meeting", "Leadership Training"):
            n_events = int(
                rng.choice(
                    [1, 2, 3, 4, 5, 6, 7, 8, 10],
                    p=[0.26, 0.16, 0.13, 0.10, 0.11, 0.09, 0.06, 0.05, 0.04],
                )
            )
        else:
            n_events = int(
                rng.choice(
                    [1, 2, 3, 4, 5, 6, 7],
                    p=[0.62, 0.16, 0.09, 0.05, 0.04, 0.02, 0.02],
                )
            )

        first_offset = int(rng.integers(0, 290))
        for j in range(n_events):
            day_offset = min(355, first_offset + int(rng.integers(3, 45)) * j)
            ev_date = start_ts + pd.Timedelta(days=day_offset)
            ev_type = (
                first_type
                if j == 0
                else str(
                    rng.choice(
                        ["Chapter Meeting", "Leadership Training", "Canvass", "Phonebank", "Community Rally"],
                        p=[0.30, 0.25, 0.22, 0.15, 0.08],
                    )
                )
            )
            rows.append(
                {
                    "participant_id": pid,
                    "event_date": ev_date.strftime("%Y-%m-%d"),
                    "event_type": ev_type,
                }
            )
    return pd.DataFrame(rows)


def _apply_pending_config_updates() -> None:
    """Apply config updates queued by the Agent before sidebar widgets instantiate."""
    pending: AnalysisConfig | None = st.session_state.pop("pending_config_update", None)
    if pending is None:
        return
    st.session_state["cfg_id_col"] = pending.id_col
    st.session_state["cfg_date_col"] = pending.date_col
    st.session_state["cfg_event_type_col"] = pending.event_type_col or "(None)"
    m_min = max(2, int(pending.medium_min))
    h_th = max(m_min + 1, int(pending.high_threshold))
    st.session_state["cfg_thresholds"] = (m_min, h_th)
    st.session_state["cfg_date_start"] = pending.date_start
    st.session_state["cfg_date_end"] = pending.date_end
    st.session_state["cfg_show_raw_line"] = bool(pending.show_raw_line)


def _init_session_defaults() -> None:
    defaults = {
        "raw_df": None,
        "dataset_name": None,
        "file_signature": None,
        "chat_history": [],
        "last_narrative": "",
        "cfg_thresholds": (2, 5),
        "cfg_event_type_col": "(None)",
        "cfg_date_start": None,
        "cfg_date_end": None,
        "cfg_show_raw_line": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _load_new_dataframe(df: pd.DataFrame, name: str, sig: str, is_demo: bool = False) -> None:
    """Initialize session state for a newly loaded dataset."""
    id_c, dt_c, note = auto_detect_columns(df)
    et_c = detect_event_type_column(df, {id_c, dt_c})
    st.session_state["raw_df"] = df
    st.session_state["dataset_name"] = name
    st.session_state["file_signature"] = sig
    st.session_state["cfg_id_col"] = id_c
    st.session_state["cfg_date_col"] = dt_c
    st.session_state["cfg_event_type_col"] = et_c or "(None)"
    st.session_state["cfg_thresholds"] = (2, 5)
    st.session_state["cfg_date_start"] = None
    st.session_state["cfg_date_end"] = None

    et_note = f" Also detected Event Type column `{et_c}` for entry-pathway stickiness analysis." if et_c else ""
    prefix = "Loaded sample dataset" if is_demo else f"Loaded `{name}`"
    st.session_state["chat_history"] = [
        {
            "role": "assistant",
            "content": (
                f"{prefix} (**{len(df):,}** rows, **{len(df.columns)}** columns). {note}{et_note}\n\n"
                "Explore the interactive chart and Civic Power benchmarks on the left, or click a quick analysis button below."
            ),
        }
    ]


def main() -> None:
    if not _check_password_gate():
        st.stop()

    _init_session_defaults()
    _apply_pending_config_updates()

    # Header
    h_col1, h_col2 = st.columns([1, 5], vertical_alignment="center")
    with h_col1:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=155)
    with h_col2:
        st.title("DPI Purple Line Analysis Agent")
        st.caption(
            "Track cumulative unique participants over time by engagement depth — "
            "Low (1 event), Medium (2–4 events), and High (5+ events / Purple Line Leaders) — "
            "with Civic Power governing readiness & retention benchmarks."
        )

    # Sidebar: Upload + Parameters + AI Settings
    with st.sidebar:
        st.header("1. Upload Data")
        uploaded = st.file_uploader(
            "Event participation file (.csv or .xlsx)",
            type=["csv", "xlsx", "xls"],
            help="Recommended under 50 MB for smooth multi-user performance.",
        )

        with st.expander("File parsing options", expanded=False):
            skip_rows = st.number_input("Rows to skip", min_value=0, max_value=100, value=0, step=1)
            sep_label = st.radio(
                "CSV separator",
                options=["Comma (,)", "Semicolon (;)", "Tab (\\t)"],
                index=0,
                horizontal=True,
            )
            sep_map = {"Comma (,)": ",", "Semicolon (;)": ";", "Tab (\\t)": "\t"}
            separator = sep_map[sep_label]

        if st.button("✨ Load Sample Demo Data", width="stretch"):
            demo_df = _generate_demo_dataset()
            _load_new_dataframe(demo_df, "sample_dpi_events.csv", "demo-v2", is_demo=True)
            st.rerun()

        if uploaded is not None:
            sig = f"{uploaded.name}:{uploaded.size}:{skip_rows}:{separator}"
            if st.session_state.get("file_signature") != sig:
                try:
                    loaded_df = load_uploaded_file(
                        uploaded.getvalue(),
                        uploaded.name,
                        skip_rows=int(skip_rows),
                        separator=separator,
                    )
                    _load_new_dataframe(loaded_df, uploaded.name, sig, is_demo=False)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to read file: {exc}")

        df: pd.DataFrame | None = st.session_state.get("raw_df")

        if df is not None and not df.empty:
            cols = [str(c) for c in df.columns]
            if st.session_state.get("cfg_id_col") not in cols:
                st.session_state["cfg_id_col"] = cols[0]
            if st.session_state.get("cfg_date_col") not in cols:
                st.session_state["cfg_date_col"] = cols[min(1, len(cols) - 1)]
            et_options = ["(None)"] + cols
            if st.session_state.get("cfg_event_type_col") not in et_options:
                st.session_state["cfg_event_type_col"] = "(None)"

            st.divider()
            st.header("2. Analysis Settings")
            st.selectbox("Unique Person ID Column", options=cols, key="cfg_id_col")
            st.selectbox("Event Date Column", options=cols, key="cfg_date_col")
            st.selectbox(
                "Event Type Column (optional)",
                options=et_options,
                key="cfg_event_type_col",
                help="If present, unlocks entry-pathway retention ('stickiness') analysis.",
            )

            st.slider(
                "Engagement Cutoffs (Medium start / High start)",
                min_value=2,
                max_value=20,
                key="cfg_thresholds",
                help="Drag left handle to set where Medium starts; drag right handle to set where High (Purple Line Leaders) starts.",
            )
            raw_m_min, raw_h_th = st.session_state["cfg_thresholds"]
            m_min = int(raw_m_min)
            h_th = max(m_min + 1, int(raw_h_th))
            low_txt = "1" if m_min == 2 else f"1–{m_min - 1}"
            med_txt = f"{m_min}" if h_th - 1 == m_min else f"{m_min}–{h_th - 1}"
            st.caption(f"Groups: Low ({low_txt}) | Medium ({med_txt}) | High (≥{h_th})")
            if raw_h_th <= raw_m_min:
                st.caption(f"Note: High must exceed Medium start; using ≥{h_th}.")

            st.checkbox("Show exact cumulative step line", key="cfg_show_raw_line")

            with st.expander("Date Range Filter", expanded=False):
                use_date_filter = st.checkbox(
                    "Enable date filter",
                    value=bool(
                        st.session_state.get("cfg_date_start")
                        or st.session_state.get("cfg_date_end")
                    ),
                )
                if use_date_filter:
                    s_val = st.date_input(
                        "From",
                        value=st.session_state.get("cfg_date_start") or date(2025, 1, 1),
                    )
                    e_val = st.date_input(
                        "To",
                        value=st.session_state.get("cfg_date_end") or date.today(),
                    )
                    st.session_state["cfg_date_start"] = s_val
                    st.session_state["cfg_date_end"] = e_val
                else:
                    st.session_state["cfg_date_start"] = None
                    st.session_state["cfg_date_end"] = None

        st.divider()
        st.header("3. AI Agent Engine")
        default_gemini = _get_secret("GEMINI_API_KEY")
        default_openai = _get_secret("OPENAI_API_KEY")
        default_idx = 1 if default_gemini else (2 if default_openai else 0)

        provider = st.selectbox(
            "Agent Provider",
            options=[
                "Built-in Smart Assistant (No API Key)",
                "Google Gemini",
                "OpenAI",
            ],
            index=default_idx,
        )
        api_key = ""
        if provider == "Google Gemini":
            api_key = st.text_input(
                "Gemini API Key",
                value=default_gemini,
                type="password",
                help="Configured via server secret or entered here for your session.",
            )
        elif provider == "OpenAI":
            api_key = st.text_input(
                "OpenAI API Key",
                value=default_openai,
                type="password",
                help="Configured via server secret or entered here for your session.",
            )

    if df is None:
        st.info(
            "👈 Upload an event participation file (`.csv` / `.xlsx`) in the sidebar, "
            "or click **✨ Load Sample Demo Data** to try the workflow."
        )
        with st.expander("Expected data format"):
            st.markdown(
                """
                Your file needs at least two columns (plus an optional Event Type column):
                - **Unique Person ID** (e.g., `person_id`, `email`, `vanid`, `member_id`)
                - **Event Date** (e.g., `2025-03-15`, `03/15/2025`, `15-Mar-2025`)
                - **Event Type** *(optional)* (e.g., `Training`, `Chapter Meeting`, `Canvass`, `Phonebank`)

                Each row represents one event participation by one person.
                """
            )
        return

    raw_m_min, raw_h_th = st.session_state["cfg_thresholds"]
    effective_m_min = int(raw_m_min)
    effective_h_th = max(effective_m_min + 1, int(raw_h_th))
    selected_et = st.session_state.get("cfg_event_type_col", "(None)")

    config = AnalysisConfig(
        id_col=st.session_state["cfg_id_col"],
        date_col=st.session_state["cfg_date_col"],
        event_type_col=None if selected_et == "(None)" else selected_et,
        high_threshold=effective_h_th,
        medium_min=effective_m_min,
        smooth_span=0.3,
        date_start=st.session_state.get("cfg_date_start"),
        date_end=st.session_state.get("cfg_date_end"),
        show_raw_line=bool(st.session_state.get("cfg_show_raw_line", False)),
    )

    col_main, col_chat = st.columns([1.65, 1.0], gap="large")

    result = None
    analysis_error = None
    try:
        result = run_purple_line_analysis(df, config)
    except Exception as exc:
        analysis_error = str(exc)

    with col_main:
        if analysis_error:
            st.error(f"Could not generate Purple Line analysis: {analysis_error}")
            st.dataframe(df.head(10), width="stretch")
        elif result is not None:
            s = result.summary
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Unique Participants", f"{s['total_unique_individuals']:,}")
            m2.metric(
                f"High (≥{s['high_threshold']} events)",
                f"{s['high_count']:,}",
                delta=f"{s['high_pct']}%",
            )
            med_range = (
                f"{s['medium_min']}"
                if s["high_threshold"] - 1 == s["medium_min"]
                else f"{s['medium_min']}–{s['high_threshold'] - 1}"
            )
            low_range = "1 event" if s["medium_min"] == 2 else f"1–{s['medium_min'] - 1} events"
            m3.metric(
                f"Medium ({med_range})",
                f"{s['medium_count']:,}",
                delta=f"{s['medium_pct']}%",
            )
            m4.metric(
                f"Low ({low_range})",
                f"{s['low_count']:,}",
                delta=f"{s['low_pct']}%",
            )

            tab_plot, tab_power, tab_leaders, tab_preview = st.tabs(
                [
                    "📈 Purple Line Chart",
                    "🏛️ Civic Power Benchmarks",
                    "🏆 Purple Line Leaders",
                    "🔍 Data Preview",
                ]
            )

            with tab_plot:
                st.plotly_chart(result.plotly_fig, width="stretch")

            with tab_power:
                st.subheader("Civic Power (2025) Organizing Benchmarks")
                b1, b2, b3 = st.columns(3)
                b1.metric("Governing Power Tier", s["power_tier"])
                ratio_val = f"{s['base_to_leader_ratio']}x" if s["base_to_leader_ratio"] is not None else "N/A"
                b2.metric("Base-to-Leader Ratio", ratio_val, help="Local benchmark: 2x+ | Statewide benchmark: 3x+")
                b3.metric(
                    "Repeat Absorption Rate",
                    f"{s['absorption_rate']}%",
                    delta=f"{round(s['absorption_rate'] - 33.0, 1)}% vs 13-IPO avg",
                )
                st.info(f"**Power Assessment:** {s['power_note']}")
                st.caption(
                    f"**Curve Timing ({s['trajectory_pattern']}):** {s['trajectory_note']} "
                    f"*(13-IPO 2024 baseline: {REPORT_BENCHMARKS['ipo_low_pct']}% Low, "
                    f"{REPORT_BENCHMARKS['ipo_med_pct']}% Medium, {REPORT_BENCHMARKS['ipo_high_pct']}% High)*"
                )

                if result.event_type_table is not None and not result.event_type_table.empty:
                    st.markdown("#### Entry Event Retention ('Stickiness' by First Event Type)")
                    st.dataframe(result.event_type_table, width="stretch", height=230)

            with tab_leaders:
                st.subheader(
                    f"Purple Line Leaders ({len(result.leaders_table):,} individuals with ≥ {config.high_threshold} events)"
                )
                search_q = st.text_input("Filter Leaders by Person ID", placeholder="Search ID...")
                leaders_view = result.leaders_table
                if search_q.strip():
                    leaders_view = leaders_view[
                        leaders_view["person_id"].str.contains(search_q.strip(), case=False, na=False)
                    ]
                st.dataframe(leaders_view, width="stretch", height=380)

            with tab_preview:
                st.caption(
                    f"Showing first 50 rows of `{st.session_state.get('dataset_name', 'dataset')}` "
                    f"({len(df):,} total rows)"
                )
                st.dataframe(df.head(50), width="stretch", height=360)

            # Save / Export Bar
            st.divider()
            st.subheader("💾 Save & Download Results")
            today_str = datetime.now().strftime("%Y-%m-%d")
            d1, d2, d3 = st.columns(3)

            with d1:
                csv_bytes = result.leaders_table.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="⬇️ Leaders Table (CSV)",
                    data=csv_bytes,
                    file_name=f"purple_line_leaders_{today_str}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            with d2:
                png_bytes = render_matplotlib_png(result, dpi=400)
                st.download_button(
                    label="⬇️ High-Res Plot (PNG)",
                    data=png_bytes,
                    file_name=f"purple_line_analysis_{today_str}.png",
                    mime="image/png",
                    width="stretch",
                )

            with d3:
                narrative = st.session_state.get("last_narrative") or (
                    f"{s['power_tier']}: {s['power_note']} "
                    f"Trajectory: {s['trajectory_pattern']} — {s['trajectory_note']}"
                )
                report_html = build_html_report(
                    result=result,
                    png_bytes=png_bytes,
                    narrative=narrative,
                    logo_path=LOGO_PATH,
                )
                st.download_button(
                    label="⬇️ Full Report (HTML)",
                    data=report_html,
                    file_name=f"dpi_purple_line_report_{today_str}.html",
                    mime="text/html",
                    width="stretch",
                )

    with col_chat:
        st.subheader("🤖 Purple Line Agent")
        st.caption(f"Engine: **{provider}**")

        # Quick prompt buttons grounded in Civic Power report
        q1, q2 = st.columns(2)
        quick_prompt: str | None = None
        if q1.button("📊 Executive Insights", width="stretch"):
            quick_prompt = "Summarize executive insights and compare against the 13-IPO Civic Power benchmarks."
        if q2.button("🏛️ Power Readiness", width="stretch"):
            quick_prompt = "Assess our governing power readiness, base-to-leader ratio, and curve timing."
        q3, q4 = st.columns(2)
        if q3.button("🪜 Retention & Pathways", width="stretch"):
            quick_prompt = "Analyze participant retention, one-timer drop-off, and entry event stickiness."
        if q4.button("🏆 Top 10 Leaders", width="stretch"):
            quick_prompt = "List the top 10 Purple Line Leaders by total events."
        q5, q6 = st.columns(2)
        if q5.button("🔧 Set High ≥ 4", width="stretch"):
            quick_prompt = "Change the High engagement threshold to 4 events."
        if q6.button("↺ Reset Defaults", width="stretch"):
            quick_prompt = "Reset all analysis parameters to defaults."

        chat_box = st.container(height=400)
        with chat_box:
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        typed_prompt = st.chat_input("Ask about power readiness, retention, or filters (e.g. Filter to H2 2025)...")
        active_prompt = quick_prompt or typed_prompt

        if active_prompt:
            st.session_state["chat_history"].append({"role": "user", "content": active_prompt})
            with st.spinner("Agent thinking..."):
                turn = run_agent_turn(
                    user_message=active_prompt,
                    history=st.session_state["chat_history"][:-1],
                    df_columns=[str(c) for c in df.columns],
                    config=config,
                    result=result,
                    provider=provider,
                    api_key=api_key,
                )
            st.session_state["chat_history"].append({"role": "assistant", "content": turn.reply})
            st.session_state["last_narrative"] = turn.reply
            if turn.new_config is not None:
                st.session_state["pending_config_update"] = turn.new_config
            st.rerun()

    st.markdown(
        """
        <div style="text-align:center; color:#777; font-size:12px; margin-top:28px;">
            Designed for the DPI Data Team • Purple Line Analysis Agent
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
