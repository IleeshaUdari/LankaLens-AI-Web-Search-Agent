# LankaLens AI — End-to-End Web Research Agent

An end-to-end agentic web research system built with **LangChain**, **LangGraph**, **Tavily Search**, **FastAPI**, and an interactive **Streamlit** frontend.

## Architecture

1. **Frontend (`app.py`)** — Multi-thread Streamlit studio with live agent reasoning status, structured executive answers, verified source cards, confidence badges, Altair telemetry analytics, and Markdown/JSON export.
2. **Backend & API (`web_search_agent.py`)** — FastAPI service (`/research`, `/research/stream`, `/health`, `/threads`) backed by LangGraph `create_agent` + `InMemorySaver` thread memory.
3. **Tools & Guardrails** — `get_current_datetime` (`Asia/Colombo` timezone) and a guarded `web_search` wrapper around `TavilySearch` with per-turn query deduplication, a search-budget cap, and `GraphRecursionError` fallback.
4. **Structured Output** — `ToolStrategy(ResearchAnswer)` enforces `answer`, `key_points`, `sources`, `confidence`, `confidence_reason`, and `follow_up_questions`.

## Quick Start

Start the FastAPI backend (Terminal 1):

```powershell
E:\C Clarke Institute\C LLM\LLMEngineering\.venv\Scripts\python.exe -m uvicorn web_search_agent:app --host 127.0.0.1 --port 8000
```

Start the Streamlit frontend (Terminal 2):

```powershell
E:\C Clarke Institute\C LLM\LLMEngineering\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

Or run the helper script:

```powershell
.\run_app.ps1
```
