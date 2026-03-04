FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY packages/common /app/packages/common
COPY packages/simulator /app/packages/simulator

RUN cd /app/packages/common && uv pip install --system -e .
RUN cd /app/packages/simulator && uv pip install --system -e .

ENV PYTHONUNBUFFERED=1
ENV SIMULATOR_LOG_DIR=/app/logs

EXPOSE 8001 4840
CMD ["uvicorn", "refinery_sim.api:app", "--host", "0.0.0.0", "--port", "8001"]
