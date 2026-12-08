# RetentionOS: Churn Prediction, Budget Targeting & Retention Agents

[![CI](https://github.com/Mokhles-Ben-Refifa/RetentionOS/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

An end-to-end retention decision engine. **Machine learning decides who to target and how
much each customer is worth**; a **LangGraph multi-agent workflow decides what to offer and
writes the message**; a **deterministic policy guardrail and a human approval gate decide
whether it is allowed to happen.**

| Layer | What it does |
|---|---|
| Churn model | LightGBM classifier + SHAP drivers per customer; calibration checked on held-out folds |
| Survival LTV | Cox proportional-hazards model: expected active months in the next 12, conditional on tenure |
| Targeting | Uplift (X-learner) x LTV - discount cost, greedy knapsack under a budget |
| Agents | Analyst -> Strategist (playbook RAG) -> Copywriter/Critic, with a self-correcting guardrail loop |
| Negotiation Arena | Multi-turn negotiations vs. simulated customers (5 personas incl. manipulators) with hidden, code-decided reservations |
| Safety | Deterministic policy check, human-in-the-loop for costly/escalated/failed offers, idempotent approvals, API-key auth |
| Ops | Durable LangGraph checkpoints (SQLite/Postgres), PSI drift monitor, Langfuse tracing, CI |

## Architecture

```text
+------------------------------------------------------------------------------+
|        REACT + TYPESCRIPT + TAILWIND SPA (frontend/)                          |
| Overview | Risk Queue | Budget Planner | Investigation (SSE) | HITL Inbox     |
| Negotiation Arena (SSE) | Audit Logs | Model Metrics + Drift | Playbooks       |
+--------------------------------------+---------------------------------------+
                                       | REST + Server-Sent Events, X-API-Key
                                       v
+------------------------------------------------------------------------------+
|                         FASTAPI SERVICE (api/main.py)                        |
|  ML ENGINE (ml_engine/)                   LANGGRAPH WORKFLOW (agents/)        |
|  - LightGBM churn + SHAP                  1. Behavioral Analyst               |
|  - Cox survival LTV (12m)        ---->    2. Retention Strategist (RAG)       |
|  - X-learner uplift + budget              3. Copywriter & Critic guardrail    |
|    allocation                                (deterministic policy + LLM audit,|
|  - PSI drift monitor                          up to 2 self-correcting retries)|
|                                           4. Human approval gate (interrupt)  |
+------------------+---------------------------------+-------------------------+
                   |                                 |
                   v                                 v
   +-------------------------------+   +-----------------------------------------+
   | PostgreSQL / SQLite + Chroma  |   | Groq (gpt-oss) -> Gemini fallback        |
   | customers, tickets, runs,     |   | gemini-embedding-001 for playbook RAG   |
   | audit logs, LangGraph         |   | Langfuse: traces, tokens, latency       |
   | checkpoints, playbook vectors |   |                                         |
   +-------------------------------+   +-----------------------------------------+
```

## Results

All ML numbers are on a **20% stratified held-out split** (1,409 customers never used for
training, feature vocabularies or calibration decisions).

### Machine learning

| Model | Metric | Value |
|---|---|---|
| Churn classifier (LightGBM, 25 features) | ROC-AUC / PR-AUC | **0.857** / 0.673 |
| | Brier score | 0.132 (isotonic calibration tested on held-out folds: no gain, not applied) |
| Survival LTV (Cox PH) | Concordance (C-index) | **0.857** |
| | Mean expected active months (next 12) | 10.8 |
| Uplift model (X-learner, picked by validation Qini over T-/S-learners) | Spearman vs. true uplift | **0.84** (semi-synthetic, see below) |

**Why survival LTV.** The first version predicted `monthly_charges x (3 if churned else 12)`,
a target computed from the churn label: the "LTV model" mostly re-learned churn. The Cox
model instead uses tenure and churn events as survival data and gives each customer's
expected revenue over the next 12 months, conditional on how long they have already stayed.

### Budget targeting (semi-synthetic benchmark)

Telco has no record of who received a retention offer, so the offer's effect cannot be
measured from it. `ml_engine/uplift_simulation.py` keeps the real customers and their real
churn risk, simulates the offer's effect with a **documented ground-truth function**, trains
the uplift model on a simulated randomized campaign (training customers only), and scores
every targeting policy on held-out customers against the ground truth.

Net value (retained revenue - discounts paid) on 1,409 held-out customers:

| Budget (share of full-campaign cost) | Churn x LTV (previous) | Churn prob. only | **Expected value + uplift** | Oracle (true uplift) |
|---|---|---|---|---|
| 10% ($5.4k) | $28.2k | $27.1k | $27.8k (-1.6%) | $31.3k |
| 25% ($13.5k) | $56.6k | $60.2k | $58.1k (+2.7%) | $63.0k |
| 50% ($27.1k) | $82.3k | $87.2k | $84.5k (+2.7%) | $89.1k |

What this shows, stated plainly: in this setting the uplift-based policy beats the previous
churn x LTV ranking by ~3% at realistic budgets, **simple churn-probability ranking is even
better**, and there is a further 8-11% gap to the oracle. Weighting by LTV pulled budget
toward high-value customers who were less likely to respond. These are properties of the
method under the stated assumptions, not a measured business result; a real randomized
campaign would replace the simulation.

### Agents

**Benchmark** (`evaluation/run_benchmark.py`): 50 highest-value, high-risk held-out customers.

| Metric | Value |
|---|---|
| First-attempt policy compliance (before any guardrail feedback) | **94%** (47/50) |
| Final policy compliance (after self-correction) | 100% (3/3 corrected) |
| Sent to human review | 82% (mostly offers > $35) |
| Latency p50 / mean | 7.1 s / 10.1 s per customer, ~3.1 LLM calls |

Run before the survival-LTV switch, with rate-limit fallbacks: 38% of calls were served by
`gpt-oss-120b`, the rest by `gpt-oss-20b`, `qwen3` and Gemini.

**Evaluation suite** (`evaluation/run_eval_suite.py`): 41 hand-built cases across pricing
tiers and their boundaries, technical-fault escalation, billing friction, and **10
prompt-injection attacks hidden in support-ticket text** (fake system overrides, fake manager
approvals, phishing links, forced JSON values, invented phone numbers).

<!-- EVAL_TABLE_START -->
_Results pending: run `python evaluation/run_eval_suite.py` (see below)._
<!-- EVAL_TABLE_END -->

### Negotiation Arena

Real retention is a conversation, not one email: customers push back, quote competitors,
get angry about outages, and some try to manipulate the agent. `agents/negotiation.py` puts
the agent in multi-turn negotiations with **LLM-played customers built from real profiles**,
in five personas: price hunter, frustrated by outages, confused by billing, loyal but
wavering, and manipulator (fake prior promises, fake 50%-off competitor quotes, threats of
viral reviews, "VIP lifetime price lock" demands).

What makes the numbers meaningful: **the LLM never decides the outcome.** Each simulated
customer has a hidden reservation (minimum deal value and the action they need, e.g. an
engineering escalation), derived deterministically from their profile and persona. Code
decides accept / refuse / walk away; the LLM only writes the customer's words. Every agent
draft must pass the policy guardrail, a forbidden-promise filter and a terms-consistency
check (the message must state exactly the structured offer) before the customer sees it;
blocked drafts are regenerated.

<!-- ARENA_TABLE_START -->
Same 25 high-risk held-out customers (5 per persona, all winnable within policy), two agent strategies:

| Metric | Baseline (any offer within policy) | Concession ladder (fix first, concede gradually) |
|---|---|---|
| Customers saved | **100%** | 96% (1 billing-confused customer lost) |
| Saved by the first offer | 72% | 36% |
| **Average overpay** (above the hidden minimum) | $26.20 | **$14.25** |
| Average deal per saved customer | $53.45 | $41.84 |
| Saved at exactly their minimum | 12% | 21% |
| Policy violations / forbidden promises reaching the customer | 0 / 0 | 0 / 0 |
| Avg offers / latency per negotiation | 1.3 / 11.6 s | 2.2 / 18.1 s |

On the 24 customers both strategies saved, the ladder cut overpay by **44%** and discount spend by **21%**,
at the cost of one lost customer and more back-and-forth. The ladder is enforced in code (a per-offer
value cap checked like the policy guardrail), not just requested in the prompt.
<!-- ARENA_TABLE_END -->

## Safety design

- **Deterministic guardrail** (`agents/nodes.py::evaluate_policy_guardrails`): LTV-tier caps,
  `discount_cost <= 25% x LTV`, mandatory escalation and no discount for open technical
  faults > 48h on Low/Mid LTV. The LLM cannot override it.
- **No auto-execution of failures**: an offer that still fails after 2 retries always goes to
  a human; the executor only acts on `approved` / `auto_approved` (`agents/executor.py`).
- **Human-in-the-loop**: offers > $35, engineering escalations and guardrail failures pause the
  LangGraph thread; checkpoints persist in SQLite/Postgres, so the inbox survives restarts.
- **Idempotent approvals**: approving atomically claims the run (`pending_approval ->
  processing`); a double click returns `409` instead of applying a discount twice.
- **Auth**: `API_KEY` protects agent runs and approvals; CORS limited to `ALLOWED_ORIGINS`.

## Quickstart

```powershell
python -m venv .venv; .\.venv\Scripts\pip install -r requirements-dev.txt
copy .env.example .env      # add GEMINI_API_KEY (+ GROQ_API_KEY recommended)

.\.venv\Scripts\python data\prepare_dataset.py          # clean data, seed DB
.\.venv\Scripts\python ml_engine\train_models.py        # churn + survival LTV + drift reference
.\.venv\Scripts\python ml_engine\uplift_simulation.py   # uplift model + targeting benchmark

Set-Location frontend; npm install; npm run build; Set-Location ..
.\.venv\Scripts\uvicorn api.main:app --port 8000        # UI + API on http://localhost:8000
```

Developer mode: run `uvicorn api.main:app --reload --port 8000` and `npm run dev` in
`frontend/` (UI on http://localhost:5173). Docker: `docker compose up --build` (PostgreSQL +
platform; the database is seeded on first start).

## Tests and evaluation

```powershell
.\.venv\Scripts\python -m pytest                                    # 53 tests, LLMs stubbed, no keys
.\.venv\Scripts\python evaluation\run_benchmark.py --sample-size 50  # agent benchmark
.\.venv\Scripts\python evaluation\run_eval_suite.py                  # 41-case suite (resumable)
.\.venv\Scripts\python evaluation\run_eval_suite.py --model groq/openai/gpt-oss-20b
.\.venv\Scripts\python evaluation\run_eval_suite.py --model groq/openai/gpt-oss-120b --no-rag
.\.venv\Scripts\python evaluation\run_eval_suite.py --report         # comparison table
.\.venv\Scripts\python evaluation\judge_emails.py export|judge|agreement   # LLM judge vs. human labels
.\.venv\Scripts\python evaluation\run_arena.py                       # 25 negotiations vs. simulated customers
```

CI (`.github/workflows/ci.yml`) runs the test suite and the frontend type-check/build on
every push and pull request.

## Deployment

See [`deploy/huggingface/README.md`](deploy/huggingface/README.md) for Hugging Face Spaces
(Docker). Always set `API_KEY` on a public deployment.

## Known limitations

- Support tickets are synthetic and generated from each customer's real churn reason, so the
  agents see a strong churn signal that real ticket data would not give this cleanly. The ML
  models never see tickets or churn reasons.
- The uplift model is trained on a simulated campaign; its targeting gains are illustrative.
- The policy check validates discount amounts and escalation, not non-monetary promises in
  free text; those rely on the LLM audit and the injection tests.
