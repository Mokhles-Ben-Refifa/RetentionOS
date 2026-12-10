---
title: RetentionOS
emoji: 📉
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Churn prediction + LangGraph retention agents with HITL
---

# RetentionOS on Hugging Face Spaces

This file is the Space's README (the YAML header above configures the Space). Copy it to
the root of the Space repository, next to the project files.

## Deploy steps

1. Create a Space at https://huggingface.co/new-space with **SDK: Docker** (blank template).
2. Push the project to the Space repository:
   ```bash
   git clone https://huggingface.co/spaces/<your-user>/retentionos hf-space
   # copy the project into hf-space/ (without .env, .venv, node_modules, *.db, chroma_db)
   cp deploy/huggingface/README.md hf-space/README.md
   cd hf-space && git add . && git commit -m "Deploy RetentionOS" && git push
   ```
   The `Dockerfile` builds the React app, installs Python dependencies, and `start.sh`
   seeds SQLite and trains the models on first boot. Port 7860 is the Spaces default.
3. In **Settings -> Variables and secrets**:
   - Secrets: `GEMINI_API_KEY` (required: playbook embeddings), `GROQ_API_KEY` (recommended),
     `API_KEY` (your own key: it bypasses the demo limits).
   - Variable `DEMO_MODE=1`: visitors can run the agents and the Arena without a key, limited
     to `DEMO_RUNS_PER_HOUR` (default 5) runs per visitor and `DEMO_RUNS_PER_DAY` (default 150)
     in total; every email and webhook is a dry run, even if SMTP/Resend variables are set.
   - Optional: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`.

## Notes

- Free Spaces have ephemeral disks: the SQLite database, approval inbox and LangGraph
  checkpoints reset when the Space restarts. For persistence, set `DATABASE_URL` to a
  hosted PostgreSQL (Neon, Supabase); checkpoints then go to Postgres automatically.
- Read-only pages (queue, SHAP explanations, budget planner, model metrics, drift) work
  without an API key; running agents and approving offers prompt for it.
