"""Conversational AI Agent for Purple Line engagement & Civic Power analysis.

Supports:
1. Google Gemini API (google-genai) with tool calling
2. OpenAI API (openai) with tool calling
3. Built-in Smart Assistant (no API key required; grounded in DPI Civic Power benchmarks)
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from analysis import REPORT_BENCHMARKS, AnalysisConfig, AnalysisResult


@dataclass
class AgentTurnResult:
    """Outcome of a single user message handled by the Agent."""

    reply: str
    new_config: AnalysisConfig | None = None
    mode_used: str = "built-in"


SYSTEM_PROMPT = """You are the DPI Purple Line Organizing Intelligence Agent for the Democracy & Power Innovation Fund (DPI).

Purple Line Methodology & Civic Power (2025) Report Benchmarks:
- Purple Line tracks cumulative unique participants by engagement depth:
  * Low (Grey line): 1 event (broader mobilizing base / first-time participants)
  * Medium (Blue line): 2 to (high_threshold - 1) events (repeat participants / emerging base)
  * High (Purple line): high_threshold+ events (default 5+ events; "Purple Line Leaders" — proxy for committed organizing leaders)
- Empirical thresholds from the 2025 Civic Power study across 13 IPOs (24,563 unique participants):
  * 13-IPO Aggregate Distribution: 67% participated once (Low), 23% participated 2-4 times (Medium), 9.2% reached 5+ events (High / Purple Line Leaders).
  * < 50 committed leaders: Organizations below 50 highly committed members generally struggled to translate electoral/civic engagement into policy wins.
  * 80-100 committed leaders (+ broader mobilizing base >= 2x size): Benchmark associated with local policy/governing wins.
  * 200-700 committed leaders (+ broader mobilizing base >= 3x size): Benchmark associated with statewide or cross-local issue wins (consistent across red, blue, and purple states).
- Curve & Retention Diagnostics:
  * Org A Pattern (Steady Leadership Build): Purple line grows steadily across the year alongside mobilizing peaks, enabling quick pivot into post-election governance.
  * Org B Pattern (Late Surge / "Sandcastle" Risk): Rapid grey-line growth during mobilizing peaks with a flat purple line until late in the cycle, struggling to absorb one-time participants into ongoing chapters/leadership.
  * Event Stickiness & Organizing vs. Mobilizing Balance: Mobilizing events (doorknocks, phonebanks, rallies) cast a wide net; organizing events (leader meetings, trainings, house meetings, strategy sessions) cultivate agency and convert first-timers into Purple Line leaders.

Your available tools:
- `update_analysis_settings`: update `high_threshold`, `medium_min`, `date_start`, `date_end`, or `show_raw_line`.
- `set_columns`: switch `id_col`, `date_col`, or optional `event_type_col`.
- `reset_filters`: reset thresholds (High >= 5, Medium >= 2) and date filters to DPI defaults.
- `get_top_leaders`: inspect top Purple Line Leaders.
- `get_event_type_stickiness`: inspect retention & leader conversion rates by entry event type (if an event type column is mapped).

Guidelines:
- Be concise, strategic, and grounded strictly in exact numbers from `current_summary` and tool outputs.
- Connect numbers to the Civic Power benchmarks above (governing readiness, retention vs. 67% one-timer average, steady vs. late-surge curve, and entry event stickiness when available).
- If the user asks to adjust thresholds, date filters, or columns, call the tool first, then interpret the updated results.
"""


def _retry_on_rate_limit(fn, max_retries: int = 3):
    """Execute an API call with exponential backoff on 429/rate-limit errors."""
    delay = 1.5
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = any(k in msg for k in ("429", "rate limit", "quota", "resource_exhausted"))
            if is_rate_limit and attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise


def _build_context_snapshot(
    df_columns: list[str],
    config: AnalysisConfig,
    result: AnalysisResult | None,
) -> str:
    """Summarize dataset schema and current metrics without sending full raw rows."""
    event_types = None
    if result is not None and result.event_type_table is not None:
        event_types = result.event_type_table.head(15).to_dict(orient="records")

    ctx = {
        "available_columns": df_columns,
        "current_config": {
            "id_col": config.id_col,
            "date_col": config.date_col,
            "event_type_col": config.event_type_col,
            "high_threshold": config.high_threshold,
            "medium_min": config.medium_min,
            "date_start": config.date_start.isoformat() if config.date_start else None,
            "date_end": config.date_end.isoformat() if config.date_end else None,
            "show_raw_line": config.show_raw_line,
        },
        "current_summary": result.summary if result else None,
        "entry_event_stickiness": event_types,
    }
    return json.dumps(ctx, ensure_ascii=False, indent=2)


def _apply_tool_call(
    name: str,
    args: dict[str, Any],
    df_columns: list[str],
    config: AnalysisConfig,
    result: AnalysisResult | None,
) -> tuple[dict[str, Any], AnalysisConfig]:
    """Execute a tool call requested by the LLM and return (tool_output, updated_config)."""
    updated = AnalysisConfig(
        id_col=config.id_col,
        date_col=config.date_col,
        event_type_col=config.event_type_col,
        high_threshold=config.high_threshold,
        medium_min=config.medium_min,
        smooth_span=config.smooth_span,
        date_start=config.date_start,
        date_end=config.date_end,
        show_raw_line=config.show_raw_line,
    )

    if name == "update_analysis_settings":
        if args.get("high_threshold") is not None:
            updated.high_threshold = max(3, int(args["high_threshold"]))
        if args.get("medium_min") is not None:
            updated.medium_min = max(2, int(args["medium_min"]))
        if updated.high_threshold <= updated.medium_min:
            updated.high_threshold = updated.medium_min + 1
        if "date_start" in args:
            val = args["date_start"]
            updated.date_start = date.fromisoformat(val) if val else None
        if "date_end" in args:
            val = args["date_end"]
            updated.date_end = date.fromisoformat(val) if val else None
        if args.get("show_raw_line") is not None:
            updated.show_raw_line = bool(args["show_raw_line"])
        return {"status": "updated", "new_config": vars(updated)}, updated

    if name == "set_columns":
        id_col = args.get("id_col")
        date_col = args.get("date_col")
        et_col = args.get("event_type_col")
        if id_col and id_col in df_columns:
            updated.id_col = id_col
        if date_col and date_col in df_columns:
            updated.date_col = date_col
        if et_col == "":
            updated.event_type_col = None
        elif et_col and et_col in df_columns:
            updated.event_type_col = et_col
        return {
            "status": "columns_updated",
            "id_col": updated.id_col,
            "date_col": updated.date_col,
            "event_type_col": updated.event_type_col,
        }, updated

    if name == "reset_filters":
        updated.high_threshold = 5
        updated.medium_min = 2
        updated.smooth_span = 0.3
        updated.date_start = None
        updated.date_end = None
        updated.show_raw_line = False
        return {"status": "reset_to_defaults"}, updated

    if name == "get_top_leaders":
        top_n = min(50, max(1, int(args.get("top_n", 10))))
        if result is None or result.leaders_table.empty:
            return {"leaders": []}, updated
        rows = result.leaders_table.head(top_n).to_dict(orient="records")
        return {"leaders": rows, "total_leaders": len(result.leaders_table)}, updated

    if name == "get_event_type_stickiness":
        if result is None or result.event_type_table is None:
            return {"available": False, "note": "No Event Type column is currently selected."}, updated
        return {
            "available": True,
            "pathways": result.event_type_table.head(20).to_dict(orient="records"),
        }, updated

    return {"error": f"Unknown tool: {name}"}, updated


def _run_gemini_agent(
    user_message: str,
    history: list[dict[str, str]],
    df_columns: list[str],
    config: AnalysisConfig,
    result: AnalysisResult | None,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> AgentTurnResult:
    """Handle one turn using Google Gemini SDK with function calling."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    tool_decls = [
        types.FunctionDeclaration(
            name="update_analysis_settings",
            description="Update Purple Line engagement thresholds or date range filters.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "high_threshold": types.Schema(type=types.Type.INTEGER, description="Minimum events for High (Purple Line Leader) group. Default 5."),
                    "medium_min": types.Schema(type=types.Type.INTEGER, description="Minimum events for Medium group. Default 2."),
                    "date_start": types.Schema(type=types.Type.STRING, description="Optional YYYY-MM-DD start date filter, or empty string to clear."),
                    "date_end": types.Schema(type=types.Type.STRING, description="Optional YYYY-MM-DD end date filter, or empty string to clear."),
                    "show_raw_line": types.Schema(type=types.Type.BOOLEAN, description="Whether to overlay raw unsmoothed step lines."),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="set_columns",
            description="Select dataset columns for person_id, event_date, and optional event_type.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "id_col": types.Schema(type=types.Type.STRING),
                    "date_col": types.Schema(type=types.Type.STRING),
                    "event_type_col": types.Schema(type=types.Type.STRING),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="reset_filters",
            description="Reset thresholds and date filters back to DPI defaults.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="get_top_leaders",
            description="Return the top N Purple Line Leaders (High engagement individuals).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "top_n": types.Schema(type=types.Type.INTEGER),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="get_event_type_stickiness",
            description="Return repeat retention and leader conversion rates by entry event type.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
    ]

    snapshot = _build_context_snapshot(df_columns, config, result)
    recent_turns = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    prompt_text = (
        f"Current Dataset & Analysis State:\n{snapshot}\n\n"
        f"Recent Conversation:\n{recent_turns}\n\n"
        f"USER: {user_message}"
    )

    contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])]
    gen_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[types.Tool(function_declarations=tool_decls)],
        temperature=0.2,
    )

    response = _retry_on_rate_limit(
        lambda: client.models.generate_content(
            model=model_name,
            contents=contents,
            config=gen_config,
        )
    )

    latest_config: AnalysisConfig | None = None
    if response.function_calls:
        model_content = response.candidates[0].content
        contents.append(model_content)
        tool_parts = []
        working_cfg = config
        for fc in response.function_calls:
            out, working_cfg = _apply_tool_call(
                fc.name, dict(fc.args or {}), df_columns, working_cfg, result
            )
            latest_config = working_cfg
            tool_parts.append(types.Part.from_function_response(name=fc.name, response=out))
        contents.append(types.Content(role="user", parts=tool_parts))

        response = _retry_on_rate_limit(
            lambda: client.models.generate_content(
                model=model_name,
                contents=contents,
                config=gen_config,
            )
        )

    reply = response.text or "Updated. Please check the chart and results on the left."
    return AgentTurnResult(reply=reply, new_config=latest_config, mode_used=f"Gemini ({model_name})")


def _run_openai_agent(
    user_message: str,
    history: list[dict[str, str]],
    df_columns: list[str],
    config: AnalysisConfig,
    result: AnalysisResult | None,
    api_key: str,
    model_name: str = "gpt-4o-mini",
) -> AgentTurnResult:
    """Handle one turn using OpenAI SDK with function calling."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "update_analysis_settings",
                "description": "Update Purple Line engagement thresholds or date range filters.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "high_threshold": {"type": "integer"},
                        "medium_min": {"type": "integer"},
                        "date_start": {"type": "string", "description": "YYYY-MM-DD or empty string"},
                        "date_end": {"type": "string", "description": "YYYY-MM-DD or empty string"},
                        "show_raw_line": {"type": "boolean"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_columns",
                "description": "Select ID, Date, and optional Event Type columns from the dataset.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id_col": {"type": "string"},
                        "date_col": {"type": "string"},
                        "event_type_col": {"type": "string"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "reset_filters",
                "description": "Reset thresholds and date filters to defaults.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_top_leaders",
                "description": "Fetch the top N Purple Line Leaders.",
                "parameters": {
                    "type": "object",
                    "properties": {"top_n": {"type": "integer"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_event_type_stickiness",
                "description": "Fetch repeat retention and leader conversion rates by entry event type.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]

    snapshot = _build_context_snapshot(df_columns, config, result)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT + f"\n\nCurrent State:\n{snapshot}"}
    ]
    for m in history[-6:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_message})

    resp = _retry_on_rate_limit(
        lambda: client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=tools,
            temperature=0.2,
        )
    )

    msg = resp.choices[0].message
    latest_config: AnalysisConfig | None = None

    if msg.tool_calls:
        messages.append(msg.model_dump())
        working_cfg = config
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            out, working_cfg = _apply_tool_call(
                tc.function.name, args, df_columns, working_cfg, result
            )
            latest_config = working_cfg
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(out, ensure_ascii=False),
                }
            )
        resp = _retry_on_rate_limit(
            lambda: client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=tools,
                temperature=0.2,
            )
        )
        msg = resp.choices[0].message

    reply = msg.content or "Updated. Please check the chart and results on the left."
    return AgentTurnResult(reply=reply, new_config=latest_config, mode_used=f"OpenAI ({model_name})")


def _format_power_readiness_reply(result: AnalysisResult) -> str:
    """Build a Civic Power Report governing readiness & trajectory diagnostic."""
    s = result.summary
    ratio_str = (
        f"{s['base_to_leader_ratio']}x"
        if s["base_to_leader_ratio"] is not None
        else "N/A"
    )
    recs = []
    if s["high_count"] < 50:
        recs.append(
            f"Build toward the **50-leader minimum** (currently {s['high_count']:,}; "
            f"need {50 - s['high_count']:,} more committed leaders) before expecting durable legislative wins."
        )
    elif s["high_count"] < 80:
        recs.append(
            f"Grow from {s['high_count']:,} to **80–100 Purple Line Leaders** to match organizations "
            "that achieved consistent local policy wins in 2025."
        )
    elif s["high_count"] < 200:
        recs.append(
            f"With **{s['high_count']:,}** leaders, you are in the **local wins range (80–100+)**. "
            "Expanding toward **200+ leaders** with a 3x broader base positions you for statewide wins."
        )
    else:
        recs.append(
            f"With **{s['high_count']:,}** leaders, you meet the **200–700 statewide influence benchmark**."
        )

    if s["low_pct"] > REPORT_BENCHMARKS["ipo_low_pct"]:
        recs.append(
            f"Your one-time participant share (**{s['low_pct']}%**) exceeds the 13-IPO average (**67%**). "
            f"Re-engaging just 10% of one-timers (**{s['reengage_10pct_one_timers']:,} people**) into developmental "
            "trainings or chapter meetings could substantially deepen your Medium/High pipeline."
        )
    if "Org B" in s["trajectory_pattern"]:
        recs.append(
            "Because leader growth clustered late in the cycle, schedule immediate post-peak local team meetings "
            "to absorb new volunteers before momentum cools."
        )
    elif s["best_entry_pathway"]:
        bp = s["best_entry_pathway"]
        recs.append(
            f"Your strongest entry pathway is **`{bp['event_type']}`** ({bp['leader_conversion_pct']}% became "
            f"Purple Line leaders; {bp['repeat_rate_pct']}% returned for multiple events)—use it as a deliberate "
            "next step after large mobilizing events."
        )

    rec_lines = "\n".join(f"- {r}" for r in recs)
    return (
        f"### 🏛️ Civic Power Readiness Assessment\n"
        f"- **Power Tier**: **{s['power_tier']}**\n"
        f"  _{s['power_note']}_\n"
        f"- **Base-to-Leader Ratio**: **{ratio_str}** ({s['broader_base_count']:,} Low+Medium base vs. {s['high_count']:,} High leaders; "
        f"report benchmarks: **2x+** for local wins, **3x+** for statewide wins)\n"
        f"- **Leadership Curve Timing**: **{s['trajectory_pattern']}**\n"
        f"  _{s['trajectory_note']}_\n\n"
        f"**Recommended Next Moves:**\n{rec_lines}"
    )


def _format_retention_reply(result: AnalysisResult) -> str:
    """Build a Retention & Entry Pathways diagnostic grounded in the Civic Power report."""
    s = result.summary
    lines = [
        "### 🪜 Retention & Entry Pathways Analysis",
        (
            f"- **Repeat Absorption Rate**: **{s['absorption_rate']}%** of participants attended multiple events "
            f"({s['medium_count'] + s['high_count']:,} of {s['total_unique_individuals']:,}), vs. **33%** in the 13-IPO 2024 baseline."
        ),
        (
            f"- **One-Time Drop-Off (Low)**: **{s['low_pct']}%** ({s['low_count']:,} people) attended only once "
            f"(13-IPO benchmark: **67%**)."
        ),
        (
            f"- **Ladder Conversion**: **{s['leader_conversion_from_repeat']}%** of repeat participants reached "
            f"High / Purple Line Leader status (≥ {s['high_threshold']} events)."
        ),
        (
            f"- **Untapped Potential**: Re-engaging just **10%** of your one-time attendees would bring "
            f"**{s['reengage_10pct_one_timers']:,}** additional people back into your leadership ladder."
        ),
    ]

    if result.event_type_table is not None and not result.event_type_table.empty:
        lines.append("\n**Retention by First Event Type (Entry 'Stickiness'):**")
        for _, row in result.event_type_table.head(6).iterrows():
            lines.append(
                f"- **`{row['first_event_type']}`**: {int(row['first_time_participants']):,} first-timers → "
                f"**{row['repeat_rate_pct']}%** returned (2+ events) | "
                f"**{row['leader_conversion_pct']}%** became Purple Line Leaders"
            )
    else:
        lines.append(
            "\n*Tip: Upload a file with an Event Type column (e.g. Training, Chapter Meeting, Canvass) "
            "to see which activities retain participants best (Organizing vs. Mobilizing stickiness).*"
        )
    return "\n".join(lines)


def _format_executive_summary_reply(result: AnalysisResult) -> str:
    """Build a comprehensive executive summary combining counts and Civic Power benchmarks."""
    s = result.summary
    benchmark_cmp = (
        f"vs. 13-IPO benchmark: **9.2%** High, **23%** Medium, **67%** Low"
    )
    pathway_line = ""
    if s.get("best_entry_pathway"):
        bp = s["best_entry_pathway"]
        pathway_line = (
            f"\n- **Stickiest Entry Pathway**: **`{bp['event_type']}`** "
            f"(**{bp['repeat_rate_pct']}%** repeat rate, **{bp['leader_conversion_pct']}%** leader conversion)"
        )

    return (
        f"### 📊 Purple Line Executive Insights\n"
        f"- **Period & Scale**: {s['date_min']} to {s['date_max']} — **{s['total_unique_individuals']:,}** unique individuals "
        f"across {s['filtered_rows']:,} participations (avg **{s['avg_events_per_person']}** events/person, max **{s['max_events_single_person']}**)\n"
        f"- **Engagement Breakdown** ({benchmark_cmp}):\n"
        f"  - **High (≥ {s['high_threshold']} events / Purple Line Leaders)**: **{s['high_count']:,}** (**{s['high_pct']}%**)\n"
        f"  - **Medium ({s['medium_min']}–{s['high_threshold'] - 1} events)**: **{s['medium_count']:,}** (**{s['medium_pct']}%**)\n"
        f"  - **Low (< {s['medium_min']} events)**: **{s['low_count']:,}** (**{s['low_pct']}%**)\n"
        f"- **Governing Readiness**: **{s['power_tier']}** — {s['power_note']}\n"
        f"- **Leadership Curve**: **{s['trajectory_pattern']}** ({s['first_half_leaders_pct']}% of leaders started in the first half of the period)"
        f"{pathway_line}\n\n"
        f"💡 Try asking: *\"Assess governing readiness\"*, *\"Analyze retention & event stickiness\"*, "
        f"*\"Set High threshold to 4\"*, or *\"Show top 10 Leaders\"*."
    )


def _run_builtin_assistant(
    user_message: str,
    df_columns: list[str],
    config: AnalysisConfig,
    result: AnalysisResult | None,
) -> AgentTurnResult:
    """Zero-API-key fallback assistant handling commands and Civic Power diagnostics locally."""
    text = user_message.strip()
    lower = text.lower()

    updated = AnalysisConfig(
        id_col=config.id_col,
        date_col=config.date_col,
        event_type_col=config.event_type_col,
        high_threshold=config.high_threshold,
        medium_min=config.medium_min,
        smooth_span=config.smooth_span,
        date_start=config.date_start,
        date_end=config.date_end,
        show_raw_line=config.show_raw_line,
    )
    changed_notes: list[str] = []

    # 1. Reset command
    if any(k in lower for k in ("reset", "default")):
        updated.high_threshold = 5
        updated.medium_min = 2
        updated.smooth_span = 0.3
        updated.date_start = None
        updated.date_end = None
        updated.show_raw_line = False
        return AgentTurnResult(
            reply="Reset to DPI defaults: High >= 5 events, Medium 2–4 events, and full date range.",
            new_config=updated,
            mode_used="Smart Built-in (No API Key)",
        )

    # 2. Threshold change
    m_thresh = re.search(r"(?:high|threshold)[^\d]{0,30}(\d+)", lower) or re.search(
        r"(\d+)\s*(?:events|or more)", lower
    )
    if m_thresh:
        new_t = max(3, int(m_thresh.group(1)))
        updated.high_threshold = new_t
        if updated.high_threshold <= updated.medium_min:
            updated.medium_min = max(2, updated.high_threshold - 1)
        changed_notes.append(f"Updated **High engagement threshold** to **{new_t}+ events**")

    # 3. Year / date range filter
    dates_found = re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if len(dates_found) >= 2:
        updated.date_start = date.fromisoformat(dates_found[0])
        updated.date_end = date.fromisoformat(dates_found[1])
        changed_notes.append(f"Filtered date range to **{dates_found[0]} through {dates_found[1]}**")
    else:
        m_year = re.search(r"(?:filter|only|in|year|h1|h2)[^\d]{0,15}\b(20\d{2})\b", lower)
        if m_year:
            yr = int(m_year.group(1))
            if "h1" in lower or "first half" in lower:
                updated.date_start, updated.date_end = date(yr, 1, 1), date(yr, 6, 30)
            elif "h2" in lower or "second half" in lower:
                updated.date_start, updated.date_end = date(yr, 7, 1), date(yr, 12, 31)
            else:
                updated.date_start, updated.date_end = date(yr, 1, 1), date(yr, 12, 31)
            changed_notes.append(
                f"Filtered date range to **{updated.date_start} through {updated.date_end}**"
            )

    # 4. Toggle raw line
    if any(k in lower for k in ("raw line", "step line", "exact line")):
        updated.show_raw_line = not ("hide" in lower or "off" in lower or "disable" in lower)
        changed_notes.append(
            f"Exact cumulative step line {'enabled' if updated.show_raw_line else 'disabled'}"
        )

    # 5. Column switch if exact column name mentioned
    for col in df_columns:
        if col in text and len(col) >= 2:
            if "date" in lower and col != updated.date_col:
                updated.date_col = col
                changed_notes.append(f"Switched Event Date column to `{col}`")
            elif any(k in lower for k in ("type", "category", "activity")) and col != updated.event_type_col:
                updated.event_type_col = col
                changed_notes.append(f"Switched Event Type column to `{col}`")
            elif any(k in lower for k in ("id", "person", "member")) and col != updated.id_col:
                updated.id_col = col
                changed_notes.append(f"Switched Person ID column to `{col}`")

    if changed_notes:
        return AgentTurnResult(
            reply="Done! Applied the following updates (chart and Leaders table refreshed):\n- "
            + "\n- ".join(changed_notes),
            new_config=updated,
            mode_used="Smart Built-in (No API Key)",
        )

    if result is None:
        return AgentTurnResult(
            reply="Please upload a `.csv` or `.xlsx` participation file in the sidebar first. I will auto-detect columns and build your Purple Line analysis.",
            mode_used="Smart Built-in (No API Key)",
        )

    # 6. Executive summary query
    if any(k in lower for k in ("executive", "summarize", "summary", "overview")):
        return AgentTurnResult(
            reply=_format_executive_summary_reply(result),
            mode_used="Smart Built-in (No API Key)",
        )

    # 7. Power / Governing Readiness Benchmark query
    if any(k in lower for k in ("power", "readiness", "benchmark", "governing", "local", "state", "sandcastle", "curve")):
        return AgentTurnResult(
            reply=_format_power_readiness_reply(result),
            mode_used="Smart Built-in (No API Key)",
        )

    # 7. Retention / Entry Event Stickiness query
    if any(k in lower for k in ("retention", "sticky", "stickiness", "pathway", "entry", "one-time", "absorb", "event type", "organizing")):
        return AgentTurnResult(
            reply=_format_retention_reply(result),
            mode_used="Smart Built-in (No API Key)",
        )

    # 8. Top leaders query
    if any(k in lower for k in ("leader", "top", "highest", "most active")):
        top_df = result.leaders_table.head(10)
        if top_df.empty:
            return AgentTurnResult(
                reply=f"No Purple Line Leaders found with **>= {config.high_threshold} events** under the current filters. Try asking: *\"Set High threshold to 3\"*.",
                mode_used="Smart Built-in (No API Key)",
            )
        lines = [
            f"- `{r['person_id']}`: {r['total_participations']} events (first event: {r['first_event_date']})"
            for _, r in top_df.iterrows()
        ]
        return AgentTurnResult(
            reply=f"Found **{len(result.leaders_table):,}** Purple Line Leaders (>= {config.high_threshold} events). Top {len(top_df)}:\n"
            + "\n".join(lines),
            mode_used="Smart Built-in (No API Key)",
        )

    # 9. Default executive summary
    return AgentTurnResult(
        reply=_format_executive_summary_reply(result),
        mode_used="Smart Built-in (No API Key)",
    )


def run_agent_turn(
    user_message: str,
    history: list[dict[str, str]],
    df_columns: list[str],
    config: AnalysisConfig,
    result: AnalysisResult | None,
    provider: str,
    api_key: str,
) -> AgentTurnResult:
    """Dispatch a chat turn to the selected LLM provider or built-in assistant."""
    key = (api_key or "").strip()
    if provider == "Google Gemini" and key:
        try:
            return _run_gemini_agent(
                user_message, history, df_columns, config, result, key
            )
        except Exception as exc:
            fallback = _run_builtin_assistant(user_message, df_columns, config, result)
            fallback.reply = (
                f"⚠️ Gemini API call failed (`{exc}`). Switched to the built-in assistant:\n\n"
                + fallback.reply
            )
            return fallback

    if provider == "OpenAI" and key:
        try:
            return _run_openai_agent(
                user_message, history, df_columns, config, result, key
            )
        except Exception as exc:
            fallback = _run_builtin_assistant(user_message, df_columns, config, result)
            fallback.reply = (
                f"⚠️ OpenAI API call failed (`{exc}`). Switched to the built-in assistant:\n\n"
                + fallback.reply
            )
            return fallback

    return _run_builtin_assistant(user_message, df_columns, config, result)


def build_html_report(
    result: AnalysisResult,
    png_bytes: bytes,
    narrative: str,
    logo_path: Path | None = None,
) -> bytes:
    """Generate a self-contained HTML report with embedded logo, chart, AI summary, benchmarks, and Leaders table."""
    chart_b64 = base64.b64encode(png_bytes).decode("ascii")
    logo_html = ""
    if logo_path and logo_path.exists():
        logo_b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        logo_html = f'<img src="data:image/png;base64,{logo_b64}" alt="DPI Logo" style="height:64px; margin-bottom:8px;">'

    s = result.summary
    leaders_html = result.leaders_table.head(100).to_html(
        index=False, border=0, classes="leaders-table"
    )
    pathway_html = ""
    if result.event_type_table is not None and not result.event_type_table.empty:
        pathway_html = (
            "<h2>Entry Event Retention (Stickiness)</h2>"
            + result.event_type_table.to_html(index=False, border=0, classes="leaders-table")
        )

    narrative_html = narrative.replace("\n", "<br>")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DPI Purple Line Analysis Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 960px; margin: 32px auto; padding: 0 20px; color: #222; line-height: 1.6; }}
  .header {{ border-bottom: 2px solid #2d6a6a; padding-bottom: 16px; margin-bottom: 24px; }}
  .metrics {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
  .card {{ background: #f7f9fa; border: 1px solid #e1e6ea; border-radius: 8px; padding: 14px; }}
  .card .label {{ font-size: 12px; color: #555; text-transform: uppercase; }}
  .card .value {{ font-size: 22px; font-weight: 700; color: #1b4d4d; margin-top: 4px; }}
  .summary-box {{ background: #faf6fc; border-left: 4px solid #800080; padding: 16px 20px; border-radius: 6px; margin: 20px 0; }}
  .bench-box {{ background: #f2f7f7; border-left: 4px solid #2d6a6a; padding: 14px 18px; border-radius: 6px; margin: 16px 0; }}
  img.chart {{ width: 100%; border: 1px solid #ddd; border-radius: 6px; margin: 12px 0; }}
  table.leaders-table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }}
  table.leaders-table th, table.leaders-table td {{ border-bottom: 1px solid #e5e5e5; padding: 8px 10px; text-align: left; }}
  table.leaders-table th {{ background: #f2f5f7; }}
  .footer {{ margin-top: 40px; text-align: center; font-size: 12px; color: #777; }}
</style>
</head>
<body>
  <div class="header">
    {logo_html}
    <h1>DPI Purple Line Analysis Report</h1>
    <p style="color:#555;">Period: {s['date_min']} to {s['date_max']} | High Threshold: ≥ {s['high_threshold']} events</p>
  </div>

  <div class="metrics">
    <div class="card"><div class="label">Total Unique</div><div class="value">{s['total_unique_individuals']:,}</div></div>
    <div class="card"><div class="label">High (Leaders)</div><div class="value" style="color:#800080;">{s['high_count']:,} ({s['high_pct']}%)</div></div>
    <div class="card"><div class="label">Medium</div><div class="value" style="color:#4682B4;">{s['medium_count']:,} ({s['medium_pct']}%)</div></div>
    <div class="card"><div class="label">Low</div><div class="value" style="color:#666;">{s['low_count']:,} ({s['low_pct']}%)</div></div>
  </div>

  <div class="bench-box">
    <strong>Civic Power Benchmark:</strong> {s['power_tier']}<br>
    {s['power_note']}<br>
    <strong>Trajectory Pattern:</strong> {s['trajectory_pattern']} — {s['trajectory_note']}
  </div>

  <div class="summary-box">
    <h3 style="margin-top:0;">Agent Summary</h3>
    <p>{narrative_html}</p>
  </div>

  <h2>Purple Line Engagement Plot</h2>
  <img class="chart" src="data:image/png;base64,{chart_b64}" alt="Purple Line Chart">

  {pathway_html}

  <h2>Purple Line Leaders (Top {min(100, len(result.leaders_table))} of {len(result.leaders_table):,})</h2>
  {leaders_html}

  <div class="footer">
    Designed for the DPI Data Team • Grounded in Civic Power (2025) Organizing Benchmarks
  </div>
</body>
</html>
"""
    return html.encode("utf-8")
