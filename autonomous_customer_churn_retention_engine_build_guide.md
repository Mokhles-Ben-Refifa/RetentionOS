# Autonomous Customer Churn & Retention Engine (ML + Multi-Agent)

**End-to-End Development Guide using LightGBM, SHAP, LangGraph, Gemini API, FastAPI, PostgreSQL, Langfuse & Streamlit**

---

## 1. Project Architecture Overview

```text
+-----------------------------------------------------------------------+
|                        STREAMLIT DEMO UI                              |
|  1. High-Risk User Queue   2. SHAP Waterfall   3. Live Agent Stream   |
+-----------------------------------+-----------------------------------+
                                    | HTTP / REST
                                    v
+-----------------------------------------------------------------------+
|                       FASTAPI BACKEND SERVICE                         |
|                                                                       |
|  +-----------------------------+   +-------------------------------+  |
|  |   ML INFERENCE MODULE       |   |   LANGGRAPH MULTI-AGENT FLOW  |  |
|  | - LightGBM Churn Classifier |-->| 1. Behavioral Analyst Agent   |  |
|  | - LightGBM LTV Regressor    |   | 2. Retention Strategist Agent |  |
|  | - SHAP Feature Explainer    |   | 3. Copywriter & Guardrail     |  |
|  +-----------------------------+   +-------+---------------+-------+  |
+--------------------------------------------|---------------|----------+
                                             |               |
                         +-------------------+               +-------------------+
                         v                                                       v
        +---------------------------------+                     +---------------------------------+
        |     POSTGRESQL + CHROMA DB      |                     |   GEMINI API + LANGFUSE TRACING |
        | - User telemetry & billing logs |                     | - gemini-2.5-flash (Agents)     |
        | - Support tickets text          |                     | - text-embedding-004 (RAG)      |
        | - Retention Playbook (RAG)      |                     | - Full trace, cost & latency    |
        +---------------------------------+                     +---------------------------------+
```

---

## 2. Repository Structure

Create this exact folder layout before writing code:

```text
autonomous-churn-retention/
├── .env.example                 # API keys (GEMINI_API_KEY, LANGFUSE_*, DATABASE_URL)
├── docker-compose.yml           # PostgreSQL + FastAPI + Streamlit
├── requirements.txt             # All Python dependencies
├── data/
│   ├── prepare_dataset.py       # Downloads/cleans Kaggle churn data + generates ticket logs
│   └── playbook/                # Markdown files with company retention policies (for RAG)
│       ├── discount_rules.md
│       ├── technical_escalation.md
│       └── billing_recovery.md
├── ml_engine/
│   ├── train_models.py          # Trains LightGBM Churn + LTV models & saves artifacts
│   ├── explainer.py             # Computes per-user SHAP values
│   └── artifacts/               # Saved .joblib models & feature list
├── agents/
│   ├── state.py                 # LangGraph TypedDict state schema
│   ├── tools.py                 # SQL query tool + ChromaDB Playbook RAG tool
│   ├── nodes.py                 # Analyst, Strategist, Guardrail nodes (Gemini API)
│   └── graph.py                 # Compiled LangGraph state machine with Human-in-the-Loop
├── api/
│   └── main.py                  # FastAPI endpoints (/predict, /run-retention, /approve)
├── evaluation/
│   └── run_benchmark.py         # Evaluates ML ROC-AUC + Agent Policy Compliance on 100 cases
├── app.py                       # Streamlit interactive dashboard
└── README.md                    # Architecture diagram, metrics table & demo GIF
```

---

## 3. Step-by-Step Implementation Plan

### Step 1: Environment & Infrastructure Setup (Day 1 - Morning)

1. **Dependencies (`requirements.txt`):**
   ```text
   fastapi==0.115.0
   uvicorn==0.30.6
   streamlit==1.38.0
   pandas==2.2.2
   numpy==1.26.4
   scikit-learn==1.5.1
   lightgbm==4.5.0
   shap==0.46.0
   joblib==1.4.2
   langgraph==0.2.28
   langchain-google-genai==2.0.0
   langchain-chroma==0.1.4
   chromadb==0.5.5
   psycopg2-binary==2.9.9
   sqlalchemy==2.0.35
   langfuse==2.50.0
   plotly==5.24.0
   pydantic==2.9.0
   python-dotenv==1.0.1
   ```

2. **Environment Variables (`.env`):**
   ```env
   GEMINI_API_KEY=your_google_ai_studio_key
   DATABASE_URL=postgresql://admin:admin@localhost:5432/retention_db
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_HOST=https://cloud.langfuse.com
   ```

3. **Database Setup (`docker-compose.yml`):**
   Spin up PostgreSQL with three tables:
   * `users` (`user_id`, `plan_tier`, `monthly_spend`, `tenure_months`, `weekly_sessions`, `failed_payments`, `days_since_last_login`, `churned`)
   * `support_tickets` (`ticket_id`, `user_id`, `created_at`, `status`, `category`, `description`)
   * `retention_logs` (`action_id`, `user_id`, `churn_prob`, `ltv`, `recommended_action`, `discount_offered`, `status`, `created_at`)

---

### Step 2: Data Preparation & Knowledge Base (Day 1 - Afternoon)

1. **Tabular Churn Data (`data/prepare_dataset.py`):**
   * Use the **IBM Telco Customer Churn** or **Kaggle SaaS Subscription Churn** dataset (~7,000–10,000 rows).
   * Engineer realistic behavioral features:
     * `usage_drop_ratio` (current week sessions vs. 4-week rolling average)
     * `failed_payment_count` (last 30 days)
     * `unresolved_ticket_count` & `days_since_last_ticket`
     * `estimated_ltv` (`monthly_spend * expected_remaining_months`)
   * Load the cleaned records into PostgreSQL.

2. **Linked Unstructured Support Tickets:**
   * For high-risk users in the test set, populate `support_tickets` with realistic complaints mapped to their behavioral drivers (e.g., billing failures, CSV/API timeout bugs, missing features, or pricing complaints).

3. **Retention Playbook for RAG (`data/playbook/*.md`):**
   Write 3 short, clear policy documents so your Strategist Agent has strict rules to retrieve:
   * **`discount_rules.md`:** Max 15% discount for `LTV < $300`; up to 25% or 1 free month for `LTV >= $500`. Never offer discounts for technical bugs.
   * **`technical_escalation.md`:** If an unresolved bug ticket exists (`>48h` old), trigger Tier-2 Engineering escalation + apology credit instead of a promo code.
   * **`billing_recovery.md`:** If `failed_payments > 0`, trigger smart payment retry + 7-day grace period extension.

---

### Step 3: Machine Learning & SHAP Service (Day 2 - Morning)

1. **Train Models (`ml_engine/train_models.py`):**
   * Split data 80/20 stratified on `churned`.
   * Train **Model A (Churn Classifier):** `LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight='balanced')`. Log **ROC-AUC** and **PR-AUC** (target `>0.86 ROC-AUC`).
   * Train **Model B (LTV Regressor):** `LGBMRegressor` to predict 12-month customer value.
   * Save both models and `feature_columns.json` inside `ml_engine/artifacts/`.

2. **SHAP Explainability (`ml_engine/explainer.py`):**
   * Initialize `shap.TreeExplainer(churn_model)`.
   * Write `explain_user(user_features_df)` that returns:
     * `churn_probability`: float (e.g., `0.87`)
     * `predicted_ltv`: float (e.g., `620.00`)
     * `top_drivers`: sorted list of top 4 features with their exact SHAP impact (e.g., `[{"feature": "unresolved_tickets", "value": 1, "shap_impact": +0.31}, ...]`).

---

### Step 4: Multi-Agent Workflow with Gemini API & LangGraph (Day 2 - Afternoon)

Use **`gemini-2.5-flash`** via `ChatGoogleGenerativeAI` with **structured outputs (`with_structured_output`)** so agents never break JSON parsing, and **`text-embedding-004`** for ChromaDB RAG.

1. **Define Graph State (`agents/state.py`):**
   ```python
   from typing import TypedDict, List, Optional

   class RetentionState(TypedDict):
       user_id: str
       churn_prob: float
       predicted_ltv: float
       shap_drivers: List[dict]
       db_context: str              # Output from Analyst Agent
       retrieved_policies: str      # Output from RAG tool
       strategy_plan: dict          # Output from Strategist Agent
       email_draft: str             # Output from Copywriter Agent
       guardrail_passed: bool       # Output from Guardrail Agent
       guardrail_notes: str
       human_approved: Optional[bool]
   ```

2. **Build the 4 LangGraph Nodes (`agents/nodes.py`):**
   * **Node 1 — `behavioral_analyst`:**
     * Receives `shap_drivers`. Calls a read-only SQL tool to fetch the user's `support_tickets` and recent `users` metrics from PostgreSQL.
     * Summarizes the root cause in 3 bullet points.
   * **Node 2 — `retention_strategist`:**
     * Queries ChromaDB (`data/playbook/`) using the root cause summary.
     * Uses Gemini (`temperature=0.1`) with Pydantic structured output (`ActionType`, `DiscountPercent`, `EscalateEngineering`, `Reasoning`) to pick the exact policy-compliant intervention.
   * **Node 3 — `copywriter_and_guardrail`:**
     * Drafts the personalized customer email and internal ticket escalation note.
     * Runs a deterministic + LLM guardrail check: verifies `discount_cost <= 0.25 * predicted_ltv`, checks for hallucinated promises, and sets `guardrail_passed = True/False`.
     * *Conditional Edge:* If `guardrail_passed == False`, loop back to `retention_strategist` (max 2 retries) with `guardrail_notes` to self-correct!
   * **Node 4 — `human_approval_gate`:**
     * Configure `graph.compile(checkpointer=MemorySaver(), interrupt_before=["human_approval_gate"])`.
     * Pauses execution whenever `discount_cost > $25` or `EscalateEngineering == True`, waiting for the UI button click.

3. **Add Langfuse Observability:**
   * Pass `CallbackHandler()` from `langfuse.callback` into `graph.invoke(..., config={"callbacks": [langfuse_handler]})` so every Gemini call, token count, latency, and retry loop is traced automatically.

---

### Step 5: FastAPI Backend & Evaluation Benchmark (Day 3 - Morning)

1. **API Endpoints (`api/main.py`):**
   * `GET /users/high-risk`: Returns top 20 users sorted by `churn_prob * predicted_ltv`.
   * `GET /users/{user_id}/explain`: Returns LightGBM predictions + SHAP waterfall values.
   * `POST /retention/analyze/{user_id}`: Runs the LangGraph workflow up to the human-approval interrupt and returns all agent intermediate thoughts.
   * `POST /retention/approve/{thread_id}`: Resumes the LangGraph thread and logs the final approved action to PostgreSQL.

2. **Automated Benchmark Script (`evaluation/run_benchmark.py`):**
   * Run your full pipeline on **100 test users** and compute concrete resume metrics:
     * **ML Metrics:** ROC-AUC, PR-AUC, LTV RMSE.
     * **Agent Policy Compliance Rate:** % of generated offers that strictly obeyed LTV discount caps and bug-escalation rules.
     * **Guardrail Self-Correction Rate:** % of invalid drafts caught and fixed before human review.
     * **Latency & Cost:** Average seconds per user and Gemini API cost per 100 investigations (from Langfuse).

---

### Step 6: Interactive Streamlit Demo & Deployment (Day 3 - Afternoon)

Build `app.py` with 3 clean sections so anyone visiting your Hugging Face Space can test it in 30 seconds:

1. **Left Sidebar:**
   * Filter high-risk customers by minimum Churn Risk (`>70%`) and minimum LTV (`>$300`).
   * Select a customer (e.g., `User #1042 - High Risk / Bug Friction`).
2. **Main Dashboard (Top Half — ML & SHAP):**
   * KPI Cards: **Churn Risk (`87%`)**, **Predicted LTV (`$620`)**, **Max Allowed Retention Budget (`$155`)**.
   * **Plotly Horizontal Bar Chart** of SHAP values (red bars = pushing toward churn, blue bars = retention factors).
3. **Main Dashboard (Bottom Half — Live Multi-Agent Execution):**
   * **"Run Retention Agents"** button.
   * Expandable step-by-step trace cards (`st.status`) showing:
     1. *Analyst Agent SQL Findings* (raw support ticket retrieved)
     2. *Strategist Agent Playbook Citation* (exact policy rule retrieved via RAG)
     3. *Guardrail Verification Badge* (`PASSED - Margin Protected`)
   * Editable email draft box + **"Approve & Execute Action"** button (demonstrating LangGraph human-in-the-loop state resumption).

---

## 4. Deployment Checklist (Free Hosting)

* **Database:** Free PostgreSQL instance on **Neon.tech** or **Supabase** (replaces local Docker Postgres in production).
* **App Hosting:** Deploy the unified FastAPI/Streamlit app on **Hugging Face Spaces** (Docker SDK, free tier) using `GEMINI_API_KEY` and `LANGFUSE_*` in Space Secrets.
* **GitHub README:**
  * Add a clean architecture diagram at the top.
  * Embed a **45-second GIF** showing: *Select User -> View SHAP Chart -> Watch Gemini Agents Reason -> Click Approve*.
  * Include a **Benchmark Results Table** with your exact ROC-AUC, Policy Compliance %, and Latency numbers.

---

## 5. CV Entry (Copy-Paste Ready)

> **Autonomous Customer Churn & Retention Engine (ML + LangGraph)** — *GitHub | Live Demo*
> * Built an end-to-end retention platform combining **LightGBM** churn/LTV prediction (**SHAP** explainability) with a **LangGraph** multi-agent workflow (**Gemini 2.5 Flash**) to diagnose churn drivers and generate policy-compliant interventions.
> * Orchestrated Analyst, Strategist, and self-correcting Guardrail agents querying **PostgreSQL** telemetry and playbook **RAG** (**ChromaDB**), enforcing LTV margin caps with stateful human-in-the-loop approval.
> * Achieved **0.88 ROC-AUC** on churn prediction and **94% policy-compliance accuracy** across 100 test customer interventions (**<3.2s** avg latency), instrumented with **FastAPI**, **Docker**, and **Langfuse**.
> * **Stack:** Python, LangGraph, Gemini API, LightGBM, SHAP, FastAPI, PostgreSQL, ChromaDB, Docker, Langfuse