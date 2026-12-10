# Stage 1: Build React + Vite + TypeScript + Tailwind SPA
FROM node:20-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python FastAPI + ML + LangGraph Runtime serving API + SPA
FROM python:3.10-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Hugging Face Spaces run containers as uid 1000: the app must own /app to write its
# SQLite DB, LangGraph checkpoints and Chroma index there.
RUN useradd -m -u 1000 user
COPY --chown=user . .
COPY --chown=user --from=frontend-builder /frontend/dist ./frontend/dist
RUN sed -i 's/\r$//' /app/start.sh && chmod +x /app/start.sh && chown user /app
USER user

ENV DATABASE_URL=sqlite:///./retention.db
ENV CHROMA_PERSIST_DIR=/app/chroma_db
ENV PORT=7860

EXPOSE 7860 8000

CMD ["/app/start.sh"]
