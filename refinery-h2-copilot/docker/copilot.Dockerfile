FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY packages/common /app/packages/common
COPY packages/copilot /app/packages/copilot

RUN cd /app/packages/common && uv pip install --system -e .
RUN cd /app/packages/copilot && uv pip install --system -e .

ENV PYTHONUNBUFFERED=1

EXPOSE 8002
CMD ["uvicorn", "refinery_copilot.api.main:app", "--host", "0.0.0.0", "--port", "8002"]
