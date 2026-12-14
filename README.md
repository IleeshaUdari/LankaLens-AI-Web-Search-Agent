# 🔍 LankaLens AI — End-to-End Web Research Agent

## Autonomous Agentic Web Research, Source Verification & Structured Intelligence System

An end-to-end agentic web research platform powered by LangGraph, LangChain, and Tavily Search that autonomously searches the live web, evaluates source credibility, synthesizes grounded executive answers, and visualizes research telemetry in an interactive Streamlit studio.

The system combines:

- Agentic state-graph orchestration developed using Python, LangGraph, and LangChain (`web_search_agent.py`)
- Real-time web retrieval & source grounding powered by Tavily Search & FastAPI
- Multi-thread interactive research studio UI built with Streamlit & Altair (`app.py`)

---

# 📌 Project Overview

Traditional web research and standard LLM queries often struggle with:

- Outdated model training cutoffs and unverified hallucinations
- Time-consuming manual browsing across multiple search results
- Lack of source transparency, confidence scoring, and citation tracking
- Unstructured outputs that are hard to export into reports or workflows

This system automates multi-step web research using an agentic workflow that gathers live sources, verifies facts, and generates structured executive briefs.

The research output is generated using:

- LangGraph stateful agent reasoning & tool execution (`web_search_agent.py`)
- Tavily Search real-time web indexing & snippet extraction
- Confidence scoring & verified source card generation
- Interactive telemetry charts & Markdown/JSON export (`app.py`)

---

# 🎯 Project Objectives

The objectives of this system are:

- Automate real-time web research using an autonomous LangGraph agent
- Deliver grounded executive answers backed by verified web sources
- Display source confidence badges and clickable citation cards
- Visualize search latency and telemetry analytics using Altair
- Enable one-click export of research findings in Markdown and JSON formats

---

# 🧠 Agentic AI & Backend Architecture

## Core Reasoning Engine

### LangGraph + LangChain + Tavily Search + FastAPI

The system uses a stateful LangGraph agent architecture because:

- Orchestrates iterative query planning, web search tool calls, and answer synthesis
- Grounds every claim in live Tavily Search results to eliminate hallucinations
- Tracks execution steps, source counts, and confidence metrics cleanly
- Separates core agent graph logic (`web_search_agent.py`) from the Streamlit interface (`app.py`)

---

# 🔍 Research & Synthesis Pipeline

The agent processes user research queries across structured stages.

## Query Planning & Live Web Retrieval

Includes:

- Intent decomposition & search query formulation
- Real-time web search execution via Tavily Search API
- Relevant URL, title, and content snippet extraction
- Duplicate source filtering

---

## Grounded Executive Synthesis

Retrieved web evidence is transformed into structured intelligence:

- Clear, well-organized executive summary & detailed findings
- Inline source citations linked to retrieved web pages
- Confidence level classification based on source consensus

---

## Telemetry & Export Capabilities

The studio enhances research usability with:

- Altair telemetry analytics (search metrics, source relevance, execution breakdown)
- Verified source cards with direct URL links
- Downloadable research reports in `.md` (Markdown) and `.json` formats

---

## Hallucination & Source Control

The agentic pipeline maintains factual accuracy by:

- Restricting synthesis strictly to live Tavily Search evidence
- Assigning transparent confidence badges to generated responses
- Exposing live agent reasoning status during execution in the UI

---

# 🏗 System Architecture

```text
User
 ↓
Streamlit Research Studio (app.py)
 ↓
LangGraph Stateful Agent (web_search_agent.py)
 ↓
Tavily Live Web Search API
 ↓
Source Filtering & Confidence Evaluation
 ↓
LangChain Executive Answer Synthesis
 ↓
Verified Source Cards, Telemetry & Markdown/JSON Export
```

---

# 🖥 User Interface (Streamlit)

The frontend studio was developed using:

## Streamlit + Altair

The UI allows users to conduct deep web research and inspect agent reasoning without running scripts manually.

Users can:

- Submit complex research queries in a multi-thread studio interface
- Monitor live agent reasoning and search status updates
- Inspect structured executive answers with confidence badges
- Review verified source cards, Altair telemetry charts, and export reports

---

# ✨ UI Features

## Research Control & Thread Panel

The user can interact with:

- Multi-thread research query input
- Live agent execution status indicator
- Export controls (Markdown & JSON download)

---

## Research Execution Process

The application:

1. Receives user research query in Streamlit (`app.py`)
2. Invokes the LangGraph web search workflow (`web_search_agent.py`)
3. Executes real-time queries via Tavily Search
4. Evaluates source quality and synthesizes an executive answer
5. Renders source cards, confidence badges, and Altair telemetry charts

---

## Output

The application displays:

- Structured executive answer
- Confidence badge indicator
- Verified web source cards with URLs
- Interactive Altair telemetry visualizations
- Exportable Markdown & JSON research files

---

# 🛠 Technology Stack

## Programming

- Python

## Agentic AI & Orchestration

- LangGraph
- LangChain

## Web Search & Backend

- Tavily Search API
- FastAPI

## Frontend & Data Visualization

- Streamlit
- Altair

## Automation & Development Tools

- PowerShell (`run_app.ps1`)
- Visual Studio Code

---

# 📂 Project Structure

```text
LankaLens-AI-Web-Search-Agent/
│
├── .streamlit/
│     Streamlit configuration & theme settings
│
├── app.py
│     Multi-thread Streamlit studio UI, telemetry charts & export tools
│
├── web_search_agent.py
│     LangGraph & LangChain stateful agent with Tavily Search integration
│
├── run_app.ps1
│     One-click PowerShell launcher script
│
├── requirements.txt
│     Project dependencies
│
└── README.md
```

---

# ⚙ Installation

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Configure API keys

Set your LLM and Tavily Search API keys in your environment or `.streamlit/secrets.toml`:

```env
OPENAI_API_KEY=your_api_key_here
TAVILY_API_KEY=your_tavily_key_here
```

---

# ▶ Run Application

## Option 1: One-Click Launcher (PowerShell)

```powershell
.\run_app.ps1
```

## Option 2: Manual Start

Run Streamlit:

```bash
streamlit run app.py
```

The application will open in your browser.

---

# 🔄 System Workflow

```text
User Research Query
        ↓
LangGraph State Initialization
        ↓
Tavily Live Web Search
        ↓
Evidence Extraction & Grounding
        ↓
Structured Answer & Confidence Scoring
        ↓
Streamlit Studio + Altair Telemetry
        ↓
Markdown / JSON Report Export
```

---

# 📊 System Evaluation

The agent performance is evaluated using:

## Source Groundedness

Verifies that every synthesized statement maps directly to retrieved Tavily web sources.

---

## Research Latency

Tracks end-to-end search, reasoning, and synthesis execution time via telemetry logs.

---

## Output Completeness

Ensures executive answers cover multiple perspectives with structured citations.

---

# 🌐 Repository Visibility

This is a **Public Repository**.

The source code, LangGraph agent workflow, launcher script, and Streamlit studio UI are open for portfolio review and demonstration.

---

# 🚀 Future Improvements

Future upgrades:

- Deep multi-hop iterative sub-question decomposition
- PDF & academic paper search tool integration alongside web search
- Persistent database storage for saved research threads
- Side-by-side source comparison view
- Cloud deployment with Docker
- User authentication & workspace sharing

---

# 👨‍💻 Developed By

>>> Public Project >>> LangGraph + LangChain + Tavily Search + Streamlit Application Built ❤️ by <a href="https://github.com/IleeshaUdari"><strong>M.G.Ileesha Udari Sasmitha</strong></a>
