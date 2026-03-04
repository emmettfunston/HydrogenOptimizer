FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY packages/common /app/packages/common
COPY packages/copilot /app/packages/copilot

RUN cd /app/packages/common && uv pip install --system -e .
RUN cd /app/packages/copilot && uv pip install --system -e .

ENV PYTHONUNBUFFERED=1

EXPOSE 8501
CMD ["streamlit", "run", "/app/packages/copilot/refinery_copilot/ui/app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
