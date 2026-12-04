FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY src ./src
COPY data/kb ./data/kb
RUN pip install --no-cache-dir ".[api,openai,anthropic]" && python -m insightpilot.seed
EXPOSE 8000
CMD ["uvicorn", "insightpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
