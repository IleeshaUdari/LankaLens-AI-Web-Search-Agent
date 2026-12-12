"""LankaLens AI — Interactive Streamlit Frontend for the End-to-End Web Research Agent."""

from __future__ import annotations

import html
import json
from collections import Counter
from datetime import datetime
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests
import streamlit as st

import web_search_agent as backend

COLOMBO_TZ = ZoneInfo("Asia/Colombo")
DEFAULT_API_URL = "http://127.0.0.1:8000"

DEMO_PRESETS = [
    {
        "tag": "LKR & Economy",
        "title": "USD to LKR Rate Today",
        "prompt": "What is the latest USD to LKR exchange rate today and any recent Central Bank of Sri Lanka updates?",
        "topic": "finance",
    },
    {
        "tag": "Scholarships",
        "title": "2026 Sri Lankan Scholarships",
        "prompt": "Find current fully funded international undergraduate and postgraduate scholarships open for Sri Lankan students in 2026.",
        "topic": "general",
    },
    {
        "tag": "AI Engineering",
        "title": "LangGraph & Agent Trends",
        "prompt": "What are the latest production patterns and updates in LangGraph and AI web search agents in 2026?",
        "topic": "general",
    },
    {
        "tag": "Sri Lanka News",
        "title": "Education & Tech Updates",
        "prompt": "What are the latest Sri Lanka university admission, GCE A/L, or ICT sector news updates right now?",
        "topic": "news",
    },
]


st.set_page_config(
    page_title="LankaLens AI · Web Research Agent",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Inject modern glassmorphic dark UI styles."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        code, pre {
            font-family: 'JetBrains Mono', monospace !important;
        }
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 1260px;
        }
        /* Hero banner */
        .hero-card {
            position: relative;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(17, 24, 39, 0.92) 55%, rgba(8, 51, 68, 0.72) 100%);
            border: 1px solid rgba(6, 182, 212, 0.35);
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255,255,255,0.06);
        }
        .hero-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
            margin-bottom: 0.65rem;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.24rem 0.68rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .pill-cyan {
            background: rgba(6, 182, 212, 0.14);
            color: #22D3EE;
            border: 1px solid rgba(6, 182, 212, 0.35);
        }
        .pill-emerald {
            background: rgba(16, 185, 129, 0.14);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .pill-amber {
            background: rgba(245, 158, 11, 0.14);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .pill-rose {
            background: rgba(244, 63, 94, 0.15);
            color: #FB7185;
            border: 1px solid rgba(244, 63, 94, 0.35);
        }
        .pill-slate {
            background: rgba(148, 163, 184, 0.12);
            color: #CBD5E1;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            background: linear-gradient(90deg, #F8FAFC 0%, #67E8F9 55%, #34D399 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            line-height: 1.2;
        }
        .hero-sub {
            color: #94A3B8;
            font-size: 0.94rem;
            margin-top: 0.38rem;
            margin-bottom: 0;
        }
        /* KPI cards */
        .kpi-card {
            background: rgba(17, 24, 39, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 0.9rem 1.05rem;
            transition: border-color 0.2s ease;
        }
        .kpi-card:hover {
            border-color: rgba(6, 182, 212, 0.45);
        }
        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-top: 0.2rem;
        }
        .kpi-foot {
            font-size: 0.76rem;
            color: #38BDF8;
            margin-top: 0.12rem;
        }
        /* Question bubble */
        .question-banner {
            background: linear-gradient(90deg, rgba(6, 182, 212, 0.12), rgba(15, 23, 42, 0.75));
            border-left: 4px solid #06B6D4;
            border-radius: 0 12px 12px 0;
            padding: 0.85rem 1.1rem;
            margin: 1rem 0 0.75rem 0;
        }
        .question-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #22D3EE;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .question-text {
            font-size: 1.03rem;
            font-weight: 600;
            color: #F8FAFC;
        }
        /* Answer container */
        .section-title {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            font-weight: 700;
            margin: 0.9rem 0 0.45rem 0;
        }
        .takeaway-item {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(52, 211, 153, 0.22);
            border-radius: 10px;
            padding: 0.62rem 0.85rem;
            margin-bottom: 0.45rem;
            font-size: 0.91rem;
            color: #E2E8F0;
        }
        /* Source cards */
        .source-card {
            background: rgba(15, 23, 42, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.65rem;
            min-height: 138px;
        }
        .source-card:hover {
            border-color: rgba(6, 182, 212, 0.5);
        }
        .source-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            margin-bottom: 0.35rem;
        }
        .source-domain {
            font-size: 0.73rem;
            color: #38BDF8;
            font-weight: 600;
        }
        .source-title {
            font-size: 0.92rem;
            font-weight: 600;
            color: #F1F5F9;
            margin-bottom: 0.32rem;
            line-height: 1.3;
        }
        .source-snippet {
            font-size: 0.8rem;
            color: #94A3B8;
            line-height: 1.4;
            margin-bottom: 0.45rem;
        }
        .source-link {
            font-size: 0.78rem;
            color: #22D3EE !important;
            text-decoration: none;
            font-weight: 600;
        }
        /* Trace step */
        .trace-row {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.6rem 0.85rem;
            margin-bottom: 0.45rem;
        }
        /* Architecture diagram */
        .arch-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.8rem;
            margin: 0.9rem 0;
        }
        .arch-node {
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.92));
            border: 1px solid rgba(6, 182, 212, 0.3);
            border-radius: 14px;
            padding: 0.95rem;
            text-align: center;
        }
        .arch-step {
            font-size: 0.7rem;
            font-weight: 700;
            color: #22D3EE;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .arch-name {
            font-size: 0.98rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0.25rem 0;
        }
        .arch-desc {
            font-size: 0.78rem;
            color: #94A3B8;
            line-height: 1.35;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    """Initialize Streamlit session state cleanly."""
    if "threads" not in st.session_state:
        st.session_state.threads = {
            "thread-1": {
                "title": "Research Session #1",
                "created_at": datetime.now(COLOMBO_TZ).strftime("%H:%M %Z"),
                "items": [],
            }
        }
    if "active_thread_id" not in st.session_state:
        st.session_state.active_thread_id = "thread-1"
    if "thread_counter" not in st.session_state:
        st.session_state.thread_counter = 1
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None
    if "queued_topic" not in st.session_state:
        st.session_state.queued_topic = None
    if "api_base_url" not in st.session_state:
        st.session_state.api_base_url = DEFAULT_API_URL


@st.cache_data(ttl=8)
def check_api_health(api_url: str) -> dict[str, Any]:
    """Check whether the FastAPI service is reachable and configured."""
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=1.8)
        if resp.ok:
            data = resp.json()
            return {"online": True, "data": data}
    except Exception:
        pass
    return {"online": False, "data": {}}


def format_markdown_report(question: str, resp: dict[str, Any]) -> str:
    """Generate a downloadable Markdown research brief."""
    lines = [
        f"# Research Brief: {question}",
        "",
        f"- **Generated:** {resp.get('timestamp_colombo', '')}",
        f"- **Model:** `{resp.get('model_name', '')}` | **Persona:** `{resp.get('persona', '')}`",
        f"- **Confidence:** `{str(resp.get('confidence', 'medium')).upper()}` — {resp.get('confidence_reason', '')}",
        f"- **Latency:** {resp.get('latency_seconds', 0)}s | **Thread:** `{resp.get('thread_id', '')}`",
        "",
        "## Answer",
        resp.get("answer", ""),
        "",
        "## Key Takeaways",
    ]
    for kp in resp.get("key_points", []):
        lines.append(f"- {kp}")
    lines.extend(["", "## Verified Sources"])
    for idx, src in enumerate(resp.get("sources", []), start=1):
        lines.append(f"{idx}. {src}")
    return "\n".join(lines)


def run_query_with_live_status(
    *,
    question: str,
    thread_id: str,
    model_name: str,
    persona: str,
    search_topic: str,
    search_depth: str,
    max_results: int,
    temperature: float,
    use_fastapi: bool,
    api_url: str,
) -> dict[str, Any] | None:
    """Execute research via FastAPI stream or direct LangGraph engine with live UI progress."""
    payload = {
        "question": question,
        "thread_id": thread_id,
        "model_name": model_name,
        "persona": persona,
        "search_topic": search_topic,
        "search_depth": search_depth,
        "max_results": max_results,
        "temperature": temperature,
    }

    with st.status(f"Researching: \"{question[:70]}{'...' if len(question) > 70 else ''}\"", expanded=True) as status_box:
        final_data: dict[str, Any] | None = None
        try:
            if use_fastapi:
                endpoint = f"{api_url.rstrip('/')}/research/stream"
                with requests.post(endpoint, json=payload, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    for raw_line in r.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        ev = json.loads(raw_line)
                        ev_type = ev.get("event")
                        if ev_type == "error":
                            raise RuntimeError(ev.get("message", "Unknown API streaming error"))
                        elif ev_type == "final":
                            final_data = ev.get("data")
                        else:
                            status_box.write(f"• {ev.get('message', '')}")
            else:
                for ev in backend.stream_research(
                    question=question,
                    thread_id=thread_id,
                    model_name=model_name,
                    persona=persona,
                    search_topic=search_topic,
                    search_depth=search_depth,
                    max_results=max_results,
                    temperature=temperature,
                ):
                    ev_type = ev.get("event")
                    if ev_type == "final":
                        final_data = ev.get("data")
                    else:
                        status_box.write(f"• {ev.get('message', '')}")

            if final_data:
                latency = final_data.get("latency_seconds", 0)
                src_count = len(final_data.get("source_details") or final_data.get("sources") or [])
                status_box.update(
                    label=f"Research complete in {latency}s · {src_count} sources inspected",
                    state="complete",
                    expanded=False,
                )
            else:
                status_box.update(label="Research finished without structured payload", state="error")
        except Exception as exc:
            status_box.update(label=f"Research failed: {exc}", state="error")
            st.error(f"Error executing research agent: {exc}")
            return None

    return final_data


def render_confidence_badge(confidence: str) -> str:
    """Return HTML pill for confidence rating."""
    conf = (confidence or "medium").lower()
    if conf == "high":
        return '<span class="pill pill-emerald">● HIGH CONFIDENCE</span>'
    if conf == "low":
        return '<span class="pill pill-rose">▲ LOW CONFIDENCE</span>'
    return '<span class="pill pill-amber">◆ MEDIUM CONFIDENCE</span>'


def render_research_turn(turn_idx: int, item: dict[str, Any], is_latest: bool) -> None:
    """Render one complete Q&A turn with structured cards, sources, trace, and follow-ups."""
    question = item["question"]
    resp = item["response"]

    st.markdown(
        f"""
        <div class="question-banner">
            <div class="question-label">Query #{turn_idx + 1} · {html.escape(str(resp.get('timestamp_colombo', '')))}</div>
            <div class="question-text">{html.escape(question)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    conf_html = render_confidence_badge(resp.get("confidence", "medium"))
    model_pill = f'<span class="pill pill-cyan">Model: {html.escape(str(resp.get("model_name", "")))}</span>'
    topic_pill = f'<span class="pill pill-slate">{html.escape(str(resp.get("search_topic", "general")).upper())} · {html.escape(str(resp.get("search_depth", "basic")).upper())}</span>'
    latency_pill = f'<span class="pill pill-slate">⏱ {resp.get("latency_seconds", 0)}s</span>'
    tokens = (resp.get("token_usage") or {}).get("total_tokens", 0)
    token_pill = f'<span class="pill pill-slate">🪙 {tokens:,} tokens</span>' if tokens else ""

    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.75rem;">{conf_html}{model_pill}{topic_pill}{latency_pill}{token_pill}</div>',
        unsafe_allow_html=True,
    )
    if resp.get("confidence_reason"):
        st.caption(f"**Confidence Assessment:** {resp['confidence_reason']}")

    # Main Answer + Key Takeaways columns
    col_ans, col_kp = st.columns([1.65, 1.0], gap="large")
    with col_ans:
        st.markdown('<div class="section-title">Synthesized Answer</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(resp.get("answer", ""))

    with col_kp:
        st.markdown('<div class="section-title">Key Takeaways</div>', unsafe_allow_html=True)
        key_points = resp.get("key_points") or []
        if key_points:
            for idx, kp in enumerate(key_points, start=1):
                st.markdown(
                    f'<div class="takeaway-item"><strong style="color:#34D399;">0{idx}.</strong> {html.escape(str(kp))}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No separate key points extracted.")

    # Verified Sources Grid
    source_details = resp.get("source_details") or []
    if not source_details and resp.get("sources"):
        source_details = [
            {
                "title": urlparse(u).netloc.removeprefix("www.") or "Web Source",
                "url": u,
                "domain": urlparse(u).netloc.removeprefix("www."),
                "snippet": "",
                "score": None,
                "cited": True,
            }
            for u in resp["sources"]
        ]

    if source_details:
        st.markdown(
            f'<div class="section-title">Verified Web Sources ({len(source_details)})</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(2, gap="medium")
        for s_idx, src in enumerate(source_details):
            url = src.get("url", "")
            title = src.get("title") or "Web Source"
            domain = src.get("domain") or urlparse(url).netloc.removeprefix("www.")
            snippet = src.get("snippet") or "Source returned by Tavily search."
            if len(snippet) > 180:
                snippet = snippet[:177] + "..."
            score = src.get("score")
            cited = src.get("cited", False)

            cited_badge = (
                '<span class="pill pill-emerald" style="font-size:0.66rem;padding:0.12rem 0.45rem;">CITED</span>'
                if cited
                else '<span class="pill pill-slate" style="font-size:0.66rem;padding:0.12rem 0.45rem;">CONTEXT</span>'
            )
            score_html = (
                f'<span style="font-size:0.72rem;color:#94A3B8;">Relevance {int(round(score * 100))}%</span>'
                if isinstance(score, (int, float))
                else ""
            )

            with cols[s_idx % 2]:
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="source-header">
                            <span class="source-domain">🌐 {html.escape(domain)}</span>
                            <div style="display:flex;gap:0.35rem;align-items:center;">{score_html}{cited_badge}</div>
                        </div>
                        <div class="source-title">{html.escape(title)}</div>
                        <div class="source-snippet">{html.escape(snippet)}</div>
                        <a class="source-link" href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">Open verified source ↗</a>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Trace & Export Row
    c_trace, c_exp1, c_exp2 = st.columns([2.2, 0.7, 0.7])
    with c_trace:
        with st.expander("🔍 Agent Reasoning Trace & Raw Payload", expanded=False):
            tool_calls = resp.get("tool_calls") or []
            if tool_calls:
                for tc in tool_calls:
                    args_str = json.dumps(tc.get("arguments") or {}, ensure_ascii=False)
                    badge_cls = "pill-emerald" if tc.get("status") == "completed" else "pill-rose"
                    st.markdown(
                        f"""
                        <div class="trace-row">
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                                <span style="font-weight:600;color:#F8FAFC;">Step {tc.get('step')}: <code>{html.escape(str(tc.get('tool_name')))}</code></span>
                                <span class="pill {badge_cls}">{html.escape(str(tc.get('status', 'completed')).upper())}</span>
                            </div>
                            <div style="font-size:0.8rem;color:#94A3B8;margin-top:0.25rem;">Args: <code>{html.escape(args_str)}</code></div>
                            <div style="font-size:0.83rem;color:#CBD5E1;margin-top:0.2rem;">{html.escape(str(tc.get('summary', '')))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No external tool calls were needed for this turn (answered from thread memory).")

            st.json(resp, expanded=False)

    with c_exp1:
        st.download_button(
            "⬇ Export MD",
            data=format_markdown_report(question, resp),
            file_name=f"research_{resp.get('thread_id', 't')}_{turn_idx + 1}.md",
            mime="text/markdown",
            key=f"dl_md_{resp.get('thread_id')}_{turn_idx}",
            use_container_width=True,
        )
    with c_exp2:
        st.download_button(
            "⬇ Export JSON",
            data=json.dumps(resp, indent=2),
            file_name=f"research_{resp.get('thread_id', 't')}_{turn_idx + 1}.json",
            mime="application/json",
            key=f"dl_json_{resp.get('thread_id')}_{turn_idx}",
            use_container_width=True,
        )

    # Follow-up chips on the latest turn
    follow_ups = resp.get("follow_up_questions") or []
    if is_latest and follow_ups:
        st.markdown('<div class="section-title">Continue Thread (LangGraph Memory)</div>', unsafe_allow_html=True)
        f_cols = st.columns(len(follow_ups))
        for f_idx, fq in enumerate(follow_ups):
            with f_cols[f_idx]:
                if st.button(f"↪ {fq}", key=f"followup_{resp.get('thread_id')}_{turn_idx}_{f_idx}", use_container_width=True):
                    st.session_state.queued_prompt = fq
                    st.rerun()


def _render_latency_bars(rows: list[dict[str, Any]]) -> None:
    """Render a custom responsive HTML/CSS bar chart for query latencies."""
    max_lat = max((float(r.get("Latency (s)", 0) or 0) for r in rows), default=1.0) or 1.0
    bars_html = []
    for r in rows:
        lat = float(r.get("Latency (s)", 0) or 0)
        pct = max(6, int(round((lat / max_lat) * 100)))
        q_lbl = html.escape(str(r.get("Query #", "")))
        q_tip = html.escape(str(r.get("Question", "")))
        bars_html.append(
            f'<div title="{q_tip}" style="margin-bottom:0.55rem;">'
            f'<div style="display:flex;justify-content:space-between;font-size:0.8rem;color:#CBD5E1;margin-bottom:0.18rem;">'
            f'<span><strong>{q_lbl}</strong> · {q_tip}</span>'
            f'<span style="color:#22D3EE;font-weight:600;">{lat:.2f}s</span></div>'
            f'<div style="background:rgba(148,163,184,0.14);border-radius:999px;height:10px;overflow:hidden;">'
            f'<div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#06B6D4,#10B981);border-radius:999px;"></div>'
            f'</div></div>'
        )
    st.markdown(
        '<div style="background:rgba(15,23,42,0.85);border:1px solid rgba(148,163,184,0.18);border-radius:14px;padding:1rem;">'
        + "".join(bars_html)
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_confidence_breakdown(rows: list[dict[str, Any]]) -> None:
    """Render a custom SVG + legend confidence distribution card."""
    counts = Counter(str(r.get("Confidence", "MEDIUM")).upper() for r in rows)
    total = sum(counts.values()) or 1
    palette = [("HIGH", "#10B981"), ("MEDIUM", "#F59E0B"), ("LOW", "#F43F5E")]
    bars = []
    for label, color in palette:
        cnt = counts.get(label, 0)
        pct = int(round((cnt / total) * 100))
        bars.append(
            f'<div style="margin-bottom:0.65rem;">'
            f'<div style="display:flex;justify-content:space-between;font-size:0.82rem;color:#E2E8F0;margin-bottom:0.2rem;">'
            f'<span style="font-weight:600;color:{color};">{label}</span>'
            f'<span>{cnt} ({pct}%)</span></div>'
            f'<div style="background:rgba(148,163,184,0.14);border-radius:999px;height:10px;overflow:hidden;">'
            f'<div style="width:{pct}%;height:100%;background:{color};border-radius:999px;"></div>'
            f'</div></div>'
        )
    st.markdown(
        '<div style="background:rgba(15,23,42,0.85);border:1px solid rgba(148,163,184,0.18);border-radius:14px;padding:1rem;">'
        + "".join(bars)
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_html_table(headers: list[str], data_rows: list[list[Any]]) -> None:
    """Render a clean styled dark HTML table without requiring pandas."""
    th_html = "".join(
        f'<th style="text-align:left;padding:0.55rem 0.7rem;font-size:0.75rem;text-transform:uppercase;'
        f'letter-spacing:0.05em;color:#94A3B8;border-bottom:1px solid rgba(148,163,184,0.2);">{html.escape(str(h))}</th>'
        for h in headers
    )
    tr_html = []
    for row in data_rows:
        tds = "".join(
            f'<td style="padding:0.52rem 0.7rem;font-size:0.83rem;color:#E2E8F0;'
            f'border-bottom:1px solid rgba(148,163,184,0.1);">{html.escape(str(cell))}</td>'
            for cell in row
        )
        tr_html.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div style="overflow-x:auto;background:rgba(15,23,42,0.85);border:1px solid rgba(148,163,184,0.18);border-radius:12px;">'
        f'<table style="width:100%;border-collapse:collapse;"><thead><tr>{th_html}</tr></thead>'
        f'<tbody>{"".join(tr_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()
    init_state()

    api_status = check_api_health(st.session_state.api_base_url)
    api_online = api_status["online"]
    health_data = api_status["data"]

    # --- Sidebar Control Center ---
    with st.sidebar:
        st.markdown("### 🎛 Research Control Center")

        # Thread Management
        st.markdown("#### 🧵 Conversation Threads")
        thread_ids = list(st.session_state.threads.keys())
        selected_tid = st.selectbox(
            "Active Thread",
            options=thread_ids,
            index=thread_ids.index(st.session_state.active_thread_id),
            format_func=lambda tid: f"{st.session_state.threads[tid]['title']} ({len(st.session_state.threads[tid]['items'])} turns)",
        )
        st.session_state.active_thread_id = selected_tid

        sb_c1, sb_c2 = st.columns(2)
        with sb_c1:
            if st.button("＋ New Thread", use_container_width=True):
                st.session_state.thread_counter += 1
                new_tid = f"thread-{st.session_state.thread_counter}"
                st.session_state.threads[new_tid] = {
                    "title": f"Research Session #{st.session_state.thread_counter}",
                    "created_at": datetime.now(COLOMBO_TZ).strftime("%H:%M %Z"),
                    "items": [],
                }
                st.session_state.active_thread_id = new_tid
                st.rerun()
        with sb_c2:
            if st.button("🗑 Clear Thread", use_container_width=True):
                st.session_state.threads[selected_tid]["items"] = []
                backend.clear_thread(selected_tid)
                if api_online:
                    try:
                        requests.delete(f"{st.session_state.api_base_url.rstrip('/')}/threads/{selected_tid}", timeout=1.5)
                    except Exception:
                        pass
                st.rerun()

        st.divider()

        # Agent & Search Configuration
        st.markdown("#### 🧠 Agent & Search Settings")
        persona_keys = list(backend.PERSONA_PROMPTS.keys())
        persona = st.selectbox(
            "Research Persona",
            options=persona_keys,
            format_func=lambda k: backend.PERSONA_PROMPTS[k]["label"],
        )
        st.caption(backend.PERSONA_PROMPTS[persona]["description"])

        model_name = st.selectbox("LLM Model", options=backend.AVAILABLE_MODELS, index=0)

        c_top, c_dep = st.columns(2)
        with c_top:
            search_topic = st.selectbox("Tavily Topic", options=backend.SEARCH_TOPICS, index=0)
        with c_dep:
            search_depth = st.selectbox("Search Depth", options=backend.SEARCH_DEPTHS, index=0)

        max_results = st.slider("Max Web Sources", min_value=2, max_value=10, value=5)
        temperature = st.slider("Temperature", min_value=0.0, max_value=0.5, value=0.0, step=0.05)

        st.divider()

        # Execution Backend
        st.markdown("#### ⚡ Execution Runtime")
        mode_options = (
            ["FastAPI Streaming (localhost:8000)", "Direct LangGraph Engine"]
            if api_online
            else ["Direct LangGraph Engine", "FastAPI Streaming (localhost:8000)"]
        )
        exec_mode = st.radio("Transport", options=mode_options, index=0)
        use_fastapi = exec_mode.startswith("FastAPI")

        if api_online:
            st.success("FastAPI Backend: Online (`/research/stream`)")
            st.markdown(f"[Open FastAPI Swagger Docs ↗]({st.session_state.api_base_url}/docs)")
        else:
            st.warning("FastAPI Offline — running Direct LangGraph Engine.")

        keys_cfg = health_data.get("keys_configured") if api_online else {
            "openai": bool(backend.os.getenv("OPENAI_API_KEY")),
            "tavily": bool(backend.os.getenv("TAVILY_API_KEY")),
        }
        st.caption(
            f"API Keys · OpenAI: {'✅' if keys_cfg.get('openai') else '❌'} · Tavily: {'✅' if keys_cfg.get('tavily') else '❌'}"
        )

    # --- Compute Session Telemetry ---
    all_items = [
        it
        for t in st.session_state.threads.values()
        for it in t["items"]
    ]
    total_queries = len(all_items)
    total_sources = sum(len(it["response"].get("source_details") or it["response"].get("sources") or []) for it in all_items)
    avg_latency = (
        round(sum(it["response"].get("latency_seconds", 0) for it in all_items) / total_queries, 2)
        if total_queries
        else 0.0
    )
    total_tokens = sum((it["response"].get("token_usage") or {}).get("total_tokens", 0) for it in all_items)

    now_colombo = datetime.now(COLOMBO_TZ).strftime("%d %b %Y · %I:%M %p %Z")
    runtime_badge = (
        '<span class="pill pill-emerald">● FastAPI + LangGraph Live</span>'
        if api_online
        else '<span class="pill pill-cyan">● Direct LangGraph Engine</span>'
    )

    # --- Hero Banner ---
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge-row">
                {runtime_badge}
                <span class="pill pill-cyan">Asia/Colombo: {html.escape(now_colombo)}</span>
                <span class="pill pill-amber">Thread: {html.escape(st.session_state.active_thread_id)}</span>
            </div>
            <h1 class="hero-title">LankaLens AI — Autonomous Web Research Agent</h1>
            <p class="hero-sub">
                Real-time web verification with Tavily Search, Colombo temporal awareness, LangGraph thread memory,
                and strict Pydantic structured synthesis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- KPI Strip ---
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Queries Executed</div><div class="kpi-value">{total_queries}</div><div class="kpi-foot">{len(st.session_state.threads)} active thread(s)</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Sources Inspected</div><div class="kpi-value">{total_sources}</div><div class="kpi-foot">Tavily live retrieval</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Avg Latency</div><div class="kpi-value">{avg_latency}s</div><div class="kpi-foot">End-to-end tool + LLM</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Session Tokens</div><div class="kpi-value">{total_tokens:,}</div><div class="kpi-foot">Model: {html.escape(model_name)}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # --- Main Workspace Tabs ---
    tab_studio, tab_analytics, tab_arch = st.tabs(
        ["🔎 Live Research Studio", "📊 Analytics & Telemetry", "🏗 Architecture & FastAPI"]
    )

    active_thread = st.session_state.threads[st.session_state.active_thread_id]

    with tab_studio:
        # Demo Presets Bar
        with st.expander("⚡ Curated Demo Prompts (One-Click Interview Showcase)", expanded=len(active_thread["items"]) == 0):
            p_cols = st.columns(4, gap="small")
            for idx, preset in enumerate(DEMO_PRESETS):
                with p_cols[idx]:
                    st.caption(f"**{preset['tag']}**")
                    if st.button(preset["title"], key=f"preset_{idx}", use_container_width=True):
                        st.session_state.queued_prompt = preset["prompt"]
                        st.session_state.queued_topic = preset["topic"]
                        st.rerun()

        # Render conversation turns for active thread
        if not active_thread["items"]:
            st.info(
                "Ask any real-time question below or click one of the curated demo prompts above. "
                "Follow-up questions in the same thread automatically preserve conversation context via LangGraph `InMemorySaver`."
            )
        else:
            total_turns = len(active_thread["items"])
            for t_idx, item in enumerate(active_thread["items"]):
                render_research_turn(t_idx, item, is_latest=(t_idx == total_turns - 1))

        # Chat input at bottom
        user_input = st.chat_input("Ask anything requiring live web research (news, LKR rates, scholarships, tech)...")
        prompt_to_run = user_input or st.session_state.queued_prompt
        topic_override = st.session_state.queued_topic or search_topic

        if prompt_to_run:
            st.session_state.queued_prompt = None
            st.session_state.queued_topic = None

            result_data = run_query_with_live_status(
                question=prompt_to_run,
                thread_id=st.session_state.active_thread_id,
                model_name=model_name,
                persona=persona,
                search_topic=topic_override,
                search_depth=search_depth,
                max_results=max_results,
                temperature=temperature,
                use_fastapi=use_fastapi and api_online,
                api_url=st.session_state.api_base_url,
            )
            if result_data:
                active_thread["items"].append({"question": prompt_to_run, "response": result_data})
                st.rerun()

    with tab_analytics:
        st.markdown("#### Session Performance & Citation Telemetry")
        if not all_items:
            st.info("Run at least one research query in **Live Research Studio** to populate live telemetry charts.")
        else:
            rows = []
            domain_counter: Counter[str] = Counter()
            tool_counter: Counter[str] = Counter()
            for idx, it in enumerate(all_items, start=1):
                r = it["response"]
                rows.append(
                    {
                        "Query #": f"Q{idx}",
                        "Question": it["question"][:45] + ("..." if len(it["question"]) > 45 else ""),
                        "Latency (s)": r.get("latency_seconds", 0),
                        "Confidence": str(r.get("confidence", "medium")).upper(),
                        "Sources": len(r.get("source_details") or r.get("sources") or []),
                        "Tokens": (r.get("token_usage") or {}).get("total_tokens", 0),
                        "Model": r.get("model_name", ""),
                    }
                )
                for sd in r.get("source_details") or []:
                    dom = sd.get("domain") or "unknown"
                    domain_counter[dom] += 1
                for tc in r.get("tool_calls") or []:
                    tool_counter[tc.get("tool_name", "unknown")] += 1

            ch1, ch2 = st.columns(2, gap="large")
            with ch1:
                st.markdown("**Latency per Query (seconds)**")
                _render_latency_bars(rows)

            with ch2:
                st.markdown("**Confidence Distribution**")
                _render_confidence_breakdown(rows)

            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
            d1, d2 = st.columns(2, gap="large")
            with d1:
                st.markdown("**Top Retrieved Domains**")
                if domain_counter:
                    _render_html_table(["Domain", "Occurrences"], domain_counter.most_common(10))
                else:
                    st.caption("No domains recorded yet.")
            with d2:
                st.markdown("**Tool Invocations Breakdown**")
                if tool_counter:
                    _render_html_table(["Tool Name", "Calls"], tool_counter.most_common())
                else:
                    st.caption("No tool calls recorded yet.")

            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
            st.markdown("**Query Log**")
            log_headers = ["Query #", "Question", "Latency (s)", "Confidence", "Sources", "Tokens", "Model"]
            log_rows = [[r[h] for h in log_headers] for r in rows]
            _render_html_table(log_headers, log_rows)

    with tab_arch:
        st.markdown("#### End-to-End Agentic System Architecture")
        st.markdown(
            """
            <div class="arch-grid">
                <div class="arch-node">
                    <div class="arch-step">1 · Frontend</div>
                    <div class="arch-name">Streamlit Studio</div>
                    <div class="arch-desc">Interactive multi-thread UI, live streaming status, source cards & telemetry charts.</div>
                </div>
                <div class="arch-node">
                    <div class="arch-step">2 · API Layer</div>
                    <div class="arch-name">FastAPI Service</div>
                    <div class="arch-desc"><code>/research</code>, <code>/research/stream</code> (NDJSON), <code>/threads</code> & <code>/health</code>.</div>
                </div>
                <div class="arch-node">
                    <div class="arch-step">3 · Orchestrator</div>
                    <div class="arch-name">LangGraph Agent</div>
                    <div class="arch-desc"><code>create_agent</code> + <code>InMemorySaver</code> checkpointing for multi-turn memory.</div>
                </div>
                <div class="arch-node">
                    <div class="arch-step">4 · Grounding Tools</div>
                    <div class="arch-name">Tavily + Colombo TZ</div>
                    <div class="arch-desc"><code>get_current_datetime</code> (Asia/Colombo) & configurable <code>TavilySearch</code>.</div>
                </div>
                <div class="arch-node">
                    <div class="arch-step">5 · Output Contract</div>
                    <div class="arch-name">ToolStrategy Schema</div>
                    <div class="arch-desc">Enforces <code>ResearchAnswer</code>: answer, key_points, verified URLs, confidence & follow-ups.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Live API Contract (`POST /research`)")
        sample_payload = {
            "question": "What is the current USD to LKR rate today?",
            "thread_id": st.session_state.active_thread_id,
            "model_name": model_name,
            "persona": persona,
            "search_topic": search_topic,
            "search_depth": search_depth,
            "max_results": max_results,
            "temperature": temperature,
        }
        c_curl, c_py = st.columns(2, gap="large")
        with c_curl:
            st.markdown("**cURL Example**")
            st.code(
                f"curl -X POST {st.session_state.api_base_url}/research \\\n"
                f"  -H 'Content-Type: application/json' \\\n"
                f"  -d '{json.dumps(sample_payload)}'",
                language="bash",
            )
        with c_py:
            st.markdown("**Python `requests` Example**")
            st.code(
                "import requests\n\n"
                f"resp = requests.post(\n"
                f"    '{st.session_state.api_base_url}/research',\n"
                f"    json={json.dumps(sample_payload, indent=4)}\n"
                ")\n"
                "print(resp.json()['answer'])",
                language="python",
            )


if __name__ == "__main__":
    main()
