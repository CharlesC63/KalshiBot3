FROM python:3.11-slim

# Install system dependencies for eccodes (GRIB2 decoder)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libeccodes-dev \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency specification first (better layer caching)
COPY pyproject.toml .

# Install Python dependencies
RUN pip install --no-cache-dir -e ".[dev]"

# Copy source code
COPY . .

# Create required directories
RUN mkdir -p data/emos_params data/alpha_store logs

# Expose Prometheus metrics port
EXPOSE 8000

# Default: run in dry-run mode
CMD ["python", "scripts/run_bot.py", "--dry-run"]
