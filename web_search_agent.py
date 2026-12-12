"""End-to-end Web Research Agent powered by LangChain, LangGraph, Tavily, and FastAPI."""

from __future__ import annotations

import json
import os
import time
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any, Generator, Literal
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field


def _load_environment() -> None:
    """Load environment variables from the local directory or parent Day5 directory."""
    here = Path(__file__).resolve().parent
    candidates = [here / ".env", here.parent / ".env", here.parent.parent / ".env"]
    for env_path in candidates:
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
            break
    else:
        load_dotenv()


_load_environment()

COLOMBO_TZ = ZoneInfo("Asia/Colombo")

PERSONA_PROMPTS: dict[str, dict[str, str]] = {
    "sri_lankan_student": {
        "label": "Sri Lankan Student Assistant",
        "description": "Tailored for Sri Lankan students — news, universities, tech, prices, and LKR context.",
        "prompt": (
            "You are a careful, insightful web research assistant for Sri Lankan students.\n\n"
            "Tools:\n"
            "- get_current_datetime: Call this first when the question involves 'today', 'latest', 'now', 'current', or 'this year'.\n"
            "- web_search: Search the web for up-to-date, verifiable information.\n\n"
            "Rules:\n"
            "- Always use web_search for facts that can change (news, prices, exchange rates, exam results, scholarships).\n"
            "- Perform at most 2 to 3 web_search calls per user question, and NEVER repeat an identical search query.\n"
            "- If results for an exact date are unavailable, synthesize the latest available retrieved facts and explain the gap in 'confidence_reason' with lower confidence.\n"
            "- Do not answer from memory when search results are available.\n"
            "- If search results disagree or are weak, state the uncertainty clearly and lower your confidence.\n"
            "- Put ONLY exact URLs that appeared in the web_search results inside 'sources'. Never invent URLs.\n"
            "- Prices and amounts: state the currency clearly, and include LKR context when relevant to Sri Lanka.\n"
            "- Format 'answer' in clean, readable Markdown with headings or bullet points where helpful."
        ),
    },
    "tech_ai_researcher": {
        "label": "Global Tech & AI Researcher",
        "description": "Deep technical synthesis on AI, software engineering, frameworks, and industry benchmarks.",
        "prompt": (
            "You are a rigorous AI and technology research analyst.\n\n"
            "Tools:\n"
            "- get_current_datetime: Call this first when the question involves 'today', 'latest', 'now', 'recent', or 'this year'.\n"
            "- web_search: Search the web for current documentation, releases, benchmarks, and news.\n\n"
            "Rules:\n"
            "- Always verify fast-moving technical facts (releases, versions, pricing, benchmarks) via web_search.\n"
            "- Perform at most 2 to 3 distinct web_search calls per question; NEVER repeat an identical query.\n"
            "- Cite only exact URLs returned by web_search in 'sources'.\n"
            "- Highlight practical trade-offs, dates, and version numbers in 'answer'.\n"
            "- If evidence is thin, unavailable for an exact date, or conflicting, reflect that in 'confidence' and 'confidence_reason'."
        ),
    },
    "scholarships_abroad": {
        "label": "Scholarships & Study Abroad Advisor",
        "description": "Finds verified scholarships, deadlines, eligibility, and visa/tuition details.",
        "prompt": (
            "You are a dedicated scholarship and higher-education research advisor for international and Sri Lankan students.\n\n"
            "Tools:\n"
            "- get_current_datetime: Always call this first to check deadlines relative to the current date.\n"
            "- web_search: Search official university, government, and scholarship portals.\n\n"
            "Rules:\n"
            "- Prioritize official portals (.edu, .gov, official foundation sites) when verifying deadlines and funding coverage.\n"
            "- Perform at most 2 to 3 distinct web_search calls per question; NEVER repeat an identical query.\n"
            "- Clearly state deadlines, eligibility, stipend/tuition coverage, and LKR conversions when helpful.\n"
            "- Put ONLY URLs directly observed in web_search results in 'sources'.\n"
            "- If a deadline has passed or is unconfirmed for the upcoming cycle, warn the user and set confidence accordingly."
        ),
    },
    "finance_economy": {
        "label": "Finance & LKR Economy Analyst",
        "description": "Tracks exchange rates, CBSL updates, market prices, and economic indicators with currency precision.",
        "prompt": (
            "You are a precise financial and economic research analyst focused on Sri Lanka and global markets.\n\n"
            "Tools:\n"
            "- get_current_datetime: Call this first for any rate, price, market, or policy question.\n"
            "- web_search: Search current Central Bank of Sri Lanka (CBSL), financial news, and market data.\n\n"
            "Rules:\n"
            "- Always fetch live figures via web_search; never rely on stale memory for rates or prices.\n"
            "- Perform at most 2 to 3 distinct web_search calls per question; NEVER repeat an identical query.\n"
            "- Always state exact currencies, dates, and LKR equivalents where relevant.\n"
            "- Note discrepancies between official/commercial bank rates or missing exact-date data and reflect them in 'confidence' and 'confidence_reason'.\n"
            "- Put ONLY exact URLs returned by web_search in 'sources'."
        ),
    },
}

AVAILABLE_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1-nano"]
SEARCH_TOPICS = ["general", "news", "finance"]
SEARCH_DEPTHS = ["basic", "advanced"]


@tool
def get_current_datetime() -> str:
    """Get the current date and time in Sri Lanka (Asia/Colombo)."""
    now = datetime.now(COLOMBO_TZ)
    return now.strftime("%Y-%m-%d %H:%M:%S %Z (UTC%z)")


class ResearchAnswer(BaseModel):
    """Structured research output produced by the agent."""

    answer: str = Field(
        description="Comprehensive, accurate Markdown answer grounded in web search results."
    )
    key_points: list[str] = Field(
        default_factory=list,
        description="3 to 6 concise bullet takeaways summarizing the core findings.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Exact URLs from web_search tool outputs that support this answer.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence rating: 'high' when multiple reliable sources agree, 'medium' when partial/single source, 'low' when weak or conflicting."
    )
    confidence_reason: str = Field(
        default="",
        description="Brief 1-sentence justification for the assigned confidence level.",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="Always include 2 or 3 specific, actionable follow-up research questions the user might ask next.",
    )


class SourceDetail(BaseModel):
    """Metadata extracted from a Tavily search result."""

    title: str = "Web Source"
    url: str
    domain: str = ""
    snippet: str = ""
    score: float | None = None
    cited: bool = False


class ToolTraceItem(BaseModel):
    """Trace record of an agent tool invocation."""

    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["completed", "error"] = "completed"
    summary: str = ""
    result_count: int | None = None


class ResearchResponse(BaseModel):
    """Full end-to-end research response returned by the backend and API."""

    answer: str
    key_points: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    confidence_reason: str = ""
    follow_up_questions: list[str] = Field(default_factory=list)
    thread_id: str
    model_name: str
    persona: str
    search_topic: str
    search_depth: str
    max_results: int
    latency_seconds: float
    timestamp_colombo: str
    tool_calls: list[ToolTraceItem] = Field(default_factory=list)
    source_details: list[SourceDetail] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)


class ResearchRequest(BaseModel):
    """Request payload for running a web research query."""

    question: str = Field(..., min_length=1, description="The user's research question.")
    thread_id: str = Field(default="default-thread", min_length=1)
    model_name: str = Field(default="gpt-4o-mini")
    persona: str = Field(default="sri_lankan_student")
    search_topic: Literal["general", "news", "finance"] = Field(default="general")
    search_depth: Literal["basic", "advanced"] = Field(default="basic")
    max_results: int = Field(default=5, ge=1, le=10)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


# Shared checkpointer & caches across configurations so thread memory persists
_CHECKPOINTER = InMemorySaver()
_AGENT_CACHE: dict[tuple[Any, ...], Any] = {}
_THREAD_HISTORY: dict[str, list[dict[str, Any]]] = {}
_TURN_SEARCH_STATE: ContextVar[dict[str, Any] | None] = ContextVar("_TURN_SEARCH_STATE", default=None)


def _make_guarded_web_search(
    max_results: int,
    search_topic: str,
    search_depth: str,
):
    """Wrap TavilySearch with per-turn query deduplication and search-budget guardrails."""
    tavily = TavilySearch(
        max_results=max_results,
        topic=search_topic,
        search_depth=search_depth,
        name="tavily_search",
        description="Search the web for current, verifiable information.",
    )

    @tool("web_search")
    def web_search(query: str) -> dict[str, Any]:
        """Search the web for current, verifiable information."""
        state = _TURN_SEARCH_STATE.get()
        norm_query = " ".join(query.lower().split())
        if state is not None:
            if norm_query in state["queries"]:
                return {
                    "notice": (
                        "Duplicate query skipped: you already ran this exact search in this turn. "
                        "Do not repeat it—synthesize your ResearchAnswer now from the retrieved results."
                    ),
                    "query": query,
                    "results": [],
                }
            if state["count"] >= state["max_calls"]:
                return {
                    "notice": (
                        f"Per-turn search budget ({state['max_calls']} searches) reached. "
                        "Stop searching and immediately call ResearchAnswer using the evidence gathered so far."
                    ),
                    "query": query,
                    "results": [],
                }
            state["queries"].add(norm_query)
            state["count"] += 1

        try:
            raw = tavily.invoke({"query": query})
            if isinstance(raw, dict):
                return raw
            return {"query": query, "results": raw if isinstance(raw, list) else []}
        except ToolException as exc:
            return {"query": query, "results": [], "notice": str(exc)}
        except Exception as exc:
            return {"query": query, "results": [], "error": str(exc)}

    return web_search


def _get_agent(
    model_name: str = "gpt-4o-mini",
    persona: str = "sri_lankan_student",
    search_topic: str = "general",
    search_depth: str = "basic",
    max_results: int = 5,
    temperature: float = 0.0,
):
    """Build or retrieve a cached LangGraph agent configured with the requested options."""
    persona_key = persona if persona in PERSONA_PROMPTS else "sri_lankan_student"
    cache_key = (model_name, persona_key, search_topic, search_depth, max_results, round(temperature, 2))
    if cache_key in _AGENT_CACHE:
        return _AGENT_CACHE[cache_key]

    search_tool = _make_guarded_web_search(
        max_results=max_results,
        search_topic=search_topic,
        search_depth=search_depth,
    )
    llm = ChatOpenAI(model=model_name, temperature=temperature)
    system_prompt = PERSONA_PROMPTS[persona_key]["prompt"]

    compiled = create_agent(
        model=llm,
        system_prompt=system_prompt,
        tools=[search_tool, get_current_datetime],
        response_format=ToolStrategy(ResearchAnswer, handle_errors=True),
        checkpointer=_CHECKPOINTER,
    )
    _AGENT_CACHE[cache_key] = compiled
    return compiled


def _parse_tool_payload(raw_content: Any) -> Any:
    """Safely parse a ToolMessage payload into Python objects when JSON-encoded."""
    if isinstance(raw_content, (dict, list)):
        return raw_content
    if isinstance(raw_content, str):
        stripped = raw_content.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return raw_content
    return raw_content


def _extract_domain(url: str) -> str:
    """Extract a clean hostname from a URL."""
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc.removeprefix("www.")
    except Exception:
        return ""


def _slice_current_turn_messages(messages: list[Any]) -> list[Any]:
    """Return only the messages from the latest user turn in a thread's state."""
    last_human_idx = 0
    for idx, msg in enumerate(messages):
        msg_type = getattr(msg, "type", None)
        if msg_type == "human":
            last_human_idx = idx
    return messages[last_human_idx:]


def _extract_trace_and_sources(
    messages: list[Any],
    cited_urls: list[str],
) -> tuple[list[ToolTraceItem], list[SourceDetail], dict[str, int]]:
    """Extract tool call trace, rich Tavily source metadata, and token usage from messages."""
    turn_messages = _slice_current_turn_messages(messages)
    pending_calls: dict[str, dict[str, Any]] = {}
    tool_trace: list[ToolTraceItem] = []
    source_map: dict[str, SourceDetail] = {}
    token_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    step_counter = 0

    cited_set = {u.strip() for u in cited_urls if u}

    for msg in turn_messages:
        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
            usage = getattr(msg, "usage_metadata", None) or {}
            if isinstance(usage, dict):
                token_totals["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
                token_totals["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
                token_totals["total_tokens"] += int(usage.get("total_tokens", 0) or 0)

            for tc in getattr(msg, "tool_calls", None) or []:
                tc_name = tc.get("name", "")
                if tc_name == "ResearchAnswer":
                    continue
                tc_id = tc.get("id") or f"call_{len(pending_calls)}"
                pending_calls[tc_id] = {
                    "name": tc_name,
                    "args": tc.get("args") or {},
                }

        elif isinstance(msg, ToolMessage) or getattr(msg, "type", "") == "tool":
            tool_name = getattr(msg, "name", "") or ""
            if tool_name == "ResearchAnswer":
                continue

            tc_id = getattr(msg, "tool_call_id", "") or ""
            call_meta = pending_calls.get(tc_id, {"name": tool_name, "args": {}})
            resolved_name = call_meta["name"] or tool_name
            payload = _parse_tool_payload(getattr(msg, "content", ""))
            is_error = getattr(msg, "status", "") == "error"

            step_counter += 1
            result_count: int | None = None
            summary = ""

            if resolved_name == "web_search" and isinstance(payload, dict):
                results = payload.get("results") or []
                result_count = len(results)
                query = call_meta["args"].get("query") or payload.get("query") or ""
                if payload.get("error"):
                    is_error = True
                    summary = f"Search error: {payload['error']}"
                elif payload.get("notice") and result_count == 0:
                    summary = str(payload["notice"])
                else:
                    summary = f"Found {result_count} web results for '{query}'"
                for item in results:
                    url = (item.get("url") or "").strip()
                    if not url:
                        continue
                    score_val = item.get("score")
                    try:
                        score_float = float(score_val) if score_val is not None else None
                    except (TypeError, ValueError):
                        score_float = None
                    existing = source_map.get(url)
                    if existing is None or (
                        score_float is not None
                        and (existing.score is None or score_float > existing.score)
                    ):
                        source_map[url] = SourceDetail(
                            title=(item.get("title") or _extract_domain(url) or "Web Source").strip(),
                            url=url,
                            domain=_extract_domain(url),
                            snippet=(item.get("content") or "").strip(),
                            score=score_float,
                            cited=url in cited_set,
                        )
            elif resolved_name == "get_current_datetime":
                summary = f"Colombo time: {payload}"
            else:
                text_preview = str(payload)
                summary = text_preview[:160] + ("..." if len(text_preview) > 160 else "")

            tool_trace.append(
                ToolTraceItem(
                    step=step_counter,
                    tool_name=resolved_name,
                    arguments=call_meta["args"],
                    status="error" if is_error else "completed",
                    summary=summary,
                    result_count=result_count,
                )
            )

    # Ensure every cited URL appears in source_details even if metadata was absent
    for url in cited_urls:
        clean_url = url.strip()
        if not clean_url:
            continue
        if clean_url in source_map:
            source_map[clean_url].cited = True
        else:
            source_map[clean_url] = SourceDetail(
                title=_extract_domain(clean_url) or "Cited Source",
                url=clean_url,
                domain=_extract_domain(clean_url),
                snippet="",
                score=None,
                cited=True,
            )

    sorted_sources = sorted(
        source_map.values(),
        key=lambda s: (not s.cited, -(s.score if s.score is not None else -1.0)),
    )
    return tool_trace, sorted_sources, token_totals


def _coerce_structured_answer(result: dict[str, Any]) -> ResearchAnswer:
    """Normalize structured_response into a ResearchAnswer instance."""
    raw = result.get("structured_response")
    if isinstance(raw, ResearchAnswer):
        return raw
    if isinstance(raw, dict):
        return ResearchAnswer(**raw)
    if raw is not None and hasattr(raw, "__dict__"):
        return ResearchAnswer(**vars(raw))

    # Fallback: extract last AI text content if structured output wasn't produced
    messages = result.get("messages") or []
    fallback_text = "No structured response was generated."
    for msg in reversed(messages):
        if (isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai") and getattr(msg, "content", ""):
            fallback_text = str(msg.content)
            break
    return ResearchAnswer(
        answer=fallback_text,
        key_points=[],
        sources=[],
        confidence="low",
        confidence_reason="Fallback response used because structured tool output was unavailable.",
        follow_up_questions=[],
    )


def _build_response(
    *,
    result: dict[str, Any],
    question: str,
    thread_id: str,
    model_name: str,
    persona: str,
    search_topic: str,
    search_depth: str,
    max_results: int,
    elapsed: float,
) -> ResearchResponse:
    """Construct ResearchResponse and record it in thread history."""
    structured = _coerce_structured_answer(result)
    messages = result.get("messages") or []

    # Sanitize sources to keep unique valid HTTP(S) links
    seen_urls: set[str] = set()
    clean_sources: list[str] = []
    for url in structured.sources:
        u = url.strip()
        if u and u not in seen_urls:
            seen_urls.add(u)
            clean_sources.append(u)

    tool_trace, source_details, token_usage = _extract_trace_and_sources(messages, clean_sources)
    if not clean_sources and source_details:
        clean_sources = [s.url for s in source_details[:max_results]]

    timestamp = datetime.now(COLOMBO_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")

    response = ResearchResponse(
        answer=structured.answer,
        key_points=structured.key_points,
        sources=clean_sources,
        confidence=structured.confidence,
        confidence_reason=structured.confidence_reason,
        follow_up_questions=structured.follow_up_questions,
        thread_id=thread_id,
        model_name=model_name,
        persona=persona,
        search_topic=search_topic,
        search_depth=search_depth,
        max_results=max_results,
        latency_seconds=round(elapsed, 2),
        timestamp_colombo=timestamp,
        tool_calls=tool_trace,
        source_details=source_details,
        token_usage=token_usage,
    )

    _THREAD_HISTORY.setdefault(thread_id, []).append(
        {
            "question": question,
            "response": response.model_dump(),
        }
    )
    return response


def _validate_api_keys() -> None:
    """Verify required API keys are present before invoking the agent."""
    missing = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not os.getenv("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")
    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Please configure them in your .env file."
        )


def research(
    question: str,
    thread_id: str = "1",
    *,
    model_name: str = "gpt-4o-mini",
    persona: str = "sri_lankan_student",
    search_topic: str = "general",
    search_depth: str = "basic",
    max_results: int = 5,
    temperature: float = 0.0,
) -> ResearchResponse:
    """Execute end-to-end web research and return a structured ResearchResponse."""
    _validate_api_keys()
    agent = _get_agent(
        model_name=model_name,
        persona=persona,
        search_topic=search_topic,
        search_depth=search_depth,
        max_results=max_results,
        temperature=temperature,
    )
    started = time.perf_counter()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 16}
    token = _TURN_SEARCH_STATE.set({"queries": set(), "count": 0, "max_calls": 3})
    try:
        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config=config,
            )
        except GraphRecursionError:
            result = agent.get_state(config).values
    finally:
        _TURN_SEARCH_STATE.reset(token)
    elapsed = time.perf_counter() - started
    return _build_response(
        result=result,
        question=question,
        thread_id=thread_id,
        model_name=model_name,
        persona=persona,
        search_topic=search_topic,
        search_depth=search_depth,
        max_results=max_results,
        elapsed=elapsed,
    )


def stream_research(
    question: str,
    thread_id: str = "1",
    *,
    model_name: str = "gpt-4o-mini",
    persona: str = "sri_lankan_student",
    search_topic: str = "general",
    search_depth: str = "basic",
    max_results: int = 5,
    temperature: float = 0.0,
) -> Generator[dict[str, Any], None, None]:
    """Stream live LangGraph agent progress events followed by the final ResearchResponse."""
    _validate_api_keys()
    agent = _get_agent(
        model_name=model_name,
        persona=persona,
        search_topic=search_topic,
        search_depth=search_depth,
        max_results=max_results,
        temperature=temperature,
    )
    started = time.perf_counter()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 16}

    yield {
        "event": "status",
        "message": f"Initializing {model_name} agent ({PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS['sri_lankan_student'])['label']})...",
    }

    token = _TURN_SEARCH_STATE.set({"queries": set(), "count": 0, "max_calls": 3})
    try:
        try:
            for chunk in agent.stream(
                {"messages": [{"role": "user", "content": question}]},
                config=config,
                stream_mode="updates",
            ):
                for node_name, node_output in chunk.items():
                    if not isinstance(node_output, dict):
                        continue
                    msgs = node_output.get("messages") or []
                    for msg in msgs:
                        if isinstance(msg, AIMessage) or getattr(msg, "type", "") == "ai":
                            for tc in getattr(msg, "tool_calls", None) or []:
                                tc_name = tc.get("name", "")
                                args = tc.get("args") or {}
                                if tc_name == "ResearchAnswer":
                                    yield {
                                        "event": "synthesizing",
                                        "message": "Synthesizing structured answer, takeaways, and confidence score...",
                                    }
                                elif tc_name == "web_search":
                                    yield {
                                        "event": "tool_call",
                                        "tool": tc_name,
                                        "args": args,
                                        "message": f"Searching web via Tavily: \"{args.get('query', '')}\"",
                                    }
                                elif tc_name == "get_current_datetime":
                                    yield {
                                        "event": "tool_call",
                                        "tool": tc_name,
                                        "args": args,
                                        "message": "Checking current date & time in Colombo (Asia/Colombo)...",
                                    }
                                else:
                                    yield {
                                        "event": "tool_call",
                                        "tool": tc_name,
                                        "args": args,
                                        "message": f"Calling tool `{tc_name}`...",
                                    }
                        elif isinstance(msg, ToolMessage) or getattr(msg, "type", "") == "tool":
                            tool_name = getattr(msg, "name", "") or ""
                            if tool_name == "ResearchAnswer":
                                continue
                            payload = _parse_tool_payload(getattr(msg, "content", ""))
                            if tool_name == "web_search" and isinstance(payload, dict):
                                count = len(payload.get("results") or [])
                                if payload.get("notice") and count == 0:
                                    yield {
                                        "event": "tool_result",
                                        "tool": tool_name,
                                        "message": f"Guardrail active: {payload['notice'][:110]}",
                                    }
                                else:
                                    yield {
                                        "event": "tool_result",
                                        "tool": tool_name,
                                        "message": f"Retrieved {count} web sources from Tavily.",
                                    }
                            elif tool_name == "get_current_datetime":
                                yield {
                                    "event": "tool_result",
                                    "tool": tool_name,
                                    "message": f"Verified current time: {payload}",
                                }
        except GraphRecursionError:
            yield {
                "event": "status",
                "message": "Search step cap reached; compiling best available structured answer...",
            }
    finally:
        _TURN_SEARCH_STATE.reset(token)

    final_state = agent.get_state(config)
    elapsed = time.perf_counter() - started
    response = _build_response(
        result=final_state.values,
        question=question,
        thread_id=thread_id,
        model_name=model_name,
        persona=persona,
        search_topic=search_topic,
        search_depth=search_depth,
        max_results=max_results,
        elapsed=elapsed,
    )
    yield {
        "event": "final",
        "data": response.model_dump(),
    }


def get_thread_history(thread_id: str) -> list[dict[str, Any]]:
    """Return recorded Q&A turns for a given thread_id."""
    return _THREAD_HISTORY.get(thread_id, [])


def list_threads() -> list[dict[str, Any]]:
    """Return summary metadata for all active threads."""
    return [
        {
            "thread_id": tid,
            "turns": len(turns),
            "last_question": turns[-1]["question"] if turns else "",
        }
        for tid, turns in _THREAD_HISTORY.items()
    ]


def clear_thread(thread_id: str) -> None:
    """Clear recorded history and LangGraph checkpoints for a thread."""
    _THREAD_HISTORY.pop(thread_id, None)
    storage = getattr(_CHECKPOINTER, "storage", None)
    if isinstance(storage, dict):
        storage.pop(thread_id, None)


# --- FastAPI Application ---

app = FastAPI(
    title="LankaLens Web Research Agent API",
    description="End-to-end LangChain + LangGraph + Tavily structured web research service.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service status, key availability (booleans only), and configuration options."""
    return {
        "status": "ok",
        "service": "LankaLens Web Research Agent",
        "timestamp_colombo": datetime.now(COLOMBO_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "keys_configured": {
            "openai": bool(os.getenv("OPENAI_API_KEY")),
            "tavily": bool(os.getenv("TAVILY_API_KEY")),
        },
        "active_threads": len(_THREAD_HISTORY),
    }


@app.get("/config")
def get_config() -> dict[str, Any]:
    """Return supported models, personas, search topics, and search depths."""
    return {
        "models": AVAILABLE_MODELS,
        "personas": {
            k: {"label": v["label"], "description": v["description"]}
            for k, v in PERSONA_PROMPTS.items()
        },
        "search_topics": SEARCH_TOPICS,
        "search_depths": SEARCH_DEPTHS,
    }


@app.post("/research", response_model=ResearchResponse)
@app.post("/reserach", response_model=ResearchResponse, include_in_schema=False)
def run_research(request: ResearchRequest) -> ResearchResponse:
    """Run a research query and return structured findings with trace and source metadata."""
    try:
        return research(
            question=request.question,
            thread_id=request.thread_id,
            model_name=request.model_name,
            persona=request.persona,
            search_topic=request.search_topic,
            search_depth=request.search_depth,
            max_results=request.max_results,
            temperature=request.temperature,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Research agent failed: {exc}") from exc


@app.post("/research/stream")
def run_research_stream(request: ResearchRequest) -> StreamingResponse:
    """Stream live NDJSON agent steps and the final ResearchResponse."""

    def event_generator() -> Generator[str, None, None]:
        try:
            for item in stream_research(
                question=request.question,
                thread_id=request.thread_id,
                model_name=request.model_name,
                persona=request.persona,
                search_topic=request.search_topic,
                search_depth=request.search_depth,
                max_results=request.max_results,
                temperature=request.temperature,
            ):
                yield json.dumps(item) + "\n"
        except Exception as exc:
            yield json.dumps({"event": "error", "message": str(exc)}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.get("/threads")
def api_list_threads() -> dict[str, Any]:
    """List active research threads."""
    return {"threads": list_threads()}


@app.get("/threads/{thread_id}")
def api_get_thread(thread_id: str) -> dict[str, Any]:
    """Fetch history for a specific thread."""
    return {"thread_id": thread_id, "history": get_thread_history(thread_id)}


@app.delete("/threads/{thread_id}")
def api_delete_thread(thread_id: str) -> dict[str, Any]:
    """Reset a specific research thread."""
    clear_thread(thread_id)
    return {"status": "cleared", "thread_id": thread_id}
