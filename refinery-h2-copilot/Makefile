SHELL := /bin/bash

ROOT := $(CURDIR)
COMMON := $(ROOT)/packages/common
SIM := $(ROOT)/packages/simulator
COP := $(ROOT)/packages/copilot
TRN := $(ROOT)/packages/training

format:
	cd $(COMMON) && uv run ruff format . && uv run black .
	cd $(SIM) && uv run ruff format . && uv run black .
	cd $(COP) && uv run ruff format . && uv run black .
	cd $(TRN) && uv run ruff format . && uv run black .

lint:
	cd $(COMMON) && uv run ruff check .
	cd $(SIM) && uv run ruff check .
	cd $(COP) && uv run ruff check .
	cd $(TRN) && uv run ruff check .

test:
	cd $(COMMON) && uv run pytest -q
	cd $(SIM) && uv run pytest -q
	cd $(COP) && uv run pytest -q
	cd $(TRN) && uv run pytest -q

train-pipeline:
	uv run --package refinery-training python -m refinery_training.pipeline --config packages/training/config.yaml

up:
	docker-compose up --build

sim_up:
	docker-compose up --build simulator

train_h2_risk:
	uv run --package refinery-copilot python -m refinery_copilot.training.train_h2_risk --config packages/copilot/refinery_copilot/config.yaml
