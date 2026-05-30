FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

# Default: serve the FastAPI REST layer.
EXPOSE 8000
CMD ["uvicorn", "math_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
