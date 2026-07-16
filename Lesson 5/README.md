# Lesson 5: Multi-Agent Support System

This directory contains the solution for **Assignment 1 — Create a Multi-Agent Support System using LangGraph**.

## 🎯 The Assignment

The goal of this assignment was to design and implement an enterprise-grade multi-agent support system capable of handling user queries for two different departments: **IT** and **Finance**.

The required architecture involved three agents:
1. **Supervisor Agent**: Parses incoming requests and routes them to the appropriate specialist (IT or Finance).
2. **IT Agent**: Handles IT-related queries (VPNs, hardware requests, approved software). Equipped with a `ReadFile` tool to access internal IT docs and a `WebSearch` tool for external queries.
3. **Finance Agent**: Handles Finance-related queries (reimbursements, budget reports, payroll). Equipped with a `ReadFile` tool to access internal Finance docs and a `WebSearch` tool for external queries.

## 🚀 How We Solved It

We built a complete, full-stack application using **FastAPI** for the backend, **LangGraph** for the agent orchestration, and a sleek **HTML/CSS/JS** frontend. The AI logic is powered by the Groq API using the `openai/gpt-oss-120b` model.

### 1. The Multi-Agent Workflow (LangGraph)
The core logic resides in `backend/agent.py`. We utilized `langgraph` to construct a state graph representing the workflow:
- **Routing Node**: The Supervisor Agent uses the `bind_tools` pattern (structured output) to intelligently decide if a user's question belongs to IT or Finance based on the context of their query.
- **Specialist Nodes**: We used `create_react_agent` to build the IT and Finance agents. These agents loop through a thought process, actively deciding when to use their assigned tools to find information before generating a final response.

### 2. The Tools
- **Internal Knowledge Base**: We created mock internal documentation (`backend/data/it_docs.txt` and `finance_docs.txt`). Custom Python functions (`@tool`) allow the agents to read these files on demand.
- **External Web Search**: We integrated `DuckDuckGoSearchRun` to allow agents to fetch real-time public information if the query requires it.

### 3. The Backend API
We used **FastAPI** (`backend/main.py`) to wrap the LangGraph logic into a robust `/chat` REST endpoint. FastAPI is also configured to serve the frontend static files.

### 4. The Premium UI
We built a responsive, enterprise-grade UI (`backend/static/index.html`, `styles.css`, `script.js`) featuring:
- Glassmorphism design elements.
- Inter typography.
- Markdown rendering (using `marked.js`) for rich-text agent responses.
- Real-time typing indicators for a smooth user experience.

## 🛠️ How to Run Locally

### Prerequisites
Make sure you have Python installed, and you have set your `GROQ_API_KEY` in a `.env` file in the root of the `Lesson 5` folder.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the FastAPI Server:**
   ```bash
   python -m backend.main
   ```

3. **Access the UI:**
   Open your browser and navigate to [http://localhost:8000](http://localhost:8000). You can now chat with the multi-agent system!
