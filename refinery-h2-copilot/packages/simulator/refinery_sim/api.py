from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from refinery_schemas.constants import TAG_DESCRIPTIONS, TAG_UNITS
from refinery_schemas.schemas import EpisodeResult

from .baseline_policy import conservative_policy
from .env import SimulationEnvironment
from .opcua_server import RefineryOPCUAServer
from .params import SimParams
from .state import SimAction


class StartRequest(BaseModel):
    duration_minutes: int = Field(default=7 * 24 * 60, gt=0)
    seed: int = 42
    speed: float = Field(default=60.0, gt=0.0)
    controller: Literal["baseline", "hold"] = "baseline"


class StepRequest(BaseModel):
    controller: Literal["baseline", "manual"] = "baseline"
    action: dict[str, float] | None = None


class ResetRequest(BaseModel):
    seed: int = 42


class RecommendationIn(BaseModel):
    values: dict[str, float | str]


class SimManager:
    def __init__(self) -> None:
        self.env = SimulationEnvironment(
            params=SimParams(),
            seed=42,
            log_dir=os.getenv("SIMULATOR_LOG_DIR", "/app/logs"),
        )
        self.opcua = RefineryOPCUAServer()
        self._task: asyncio.Task | None = None
        self._running = False
        self._recommendation: dict[str, float | str] = {}

    async def startup(self) -> None:
        fields = [
            "s_cr",
            "s_ht",
            "F_cr",
            "F_ht",
            "confidence",
            "refusal_reason",
            "ts",
        ]
        await self.opcua.start(tags=list(TAG_UNITS.keys()) + ["H2_scarcity", "offspec", "constraint_hit"], recommendation_fields=fields)

    async def shutdown(self) -> None:
        await self.stop()
        await self.opcua.stop()

    async def start(self, req: StartRequest) -> dict:
        if self._running:
            return {"status": "already running"}
        self.env.reset(req.seed)
        self._running = True

        async def _runner() -> None:
            for _ in range(req.duration_minutes):
                if not self._running:
                    break
                if req.controller == "baseline":
                    action = conservative_policy(self.env.state, self.env.params)
                else:
                    action = SimAction(
                        s_cr=self.env.state.s_cr,
                        s_ht=self.env.state.s_ht,
                        F_cr=self.env.state.F_cr,
                        F_ht=self.env.state.F_ht,
                    )
                rec = self.env.step(action)
                await self.opcua.update_tags(rec)
                await asyncio.sleep(60.0 / req.speed)
            self._running = False

        self._task = asyncio.create_task(_runner())
        return {"status": "started", "request": req.model_dump()}

    async def stop(self) -> dict:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        return {"status": "stopped"}

    async def step_once(self, req: StepRequest) -> dict:
        if req.controller == "baseline":
            action = conservative_policy(self.env.state, self.env.params)
        else:
            if not req.action:
                raise HTTPException(status_code=400, detail="manual action is required")
            action = SimAction(**req.action)

        rec = self.env.step(action)
        await self.opcua.update_tags(rec)
        return rec

    def get_current(self) -> dict:
        if not self.env.history:
            return {
                "ts": datetime.now(tz=timezone.utc).isoformat(),
                "minute": 0,
                "message": "simulation has not advanced",
            }
        return self.env.history[-1]

    def get_history(self, minutes: int = 360) -> list[dict]:
        if minutes <= 0:
            return []
        return self.env.history[-minutes:]

    def evaluate_baseline(self, duration_minutes: int, seed: int) -> EpisodeResult:
        self.env.seed = seed
        return self.env.run_episode(duration_minutes=duration_minutes, policy=conservative_policy)


manager = SimManager()
app = FastAPI(title="Refinery Simulator API", version="0.1.0")


@app.on_event("startup")
async def _startup() -> None:
    await manager.startup()


@app.on_event("shutdown")
async def _shutdown() -> None:
    await manager.shutdown()


@app.get("/health")
def health() -> dict:
    return {"ok": True, "running": manager._running}


@app.get("/tags")
def tags() -> dict:
    return {
        "namespace": "RefinerySim",
        "opcua_path": "/RefinerySim/tags/*",
        "tags": [
            {"name": k, "unit": TAG_UNITS.get(k, ""), "description": TAG_DESCRIPTIONS.get(k, "")}
            for k in TAG_UNITS
        ],
    }


@app.post("/sim/start")
async def start_sim(req: StartRequest) -> dict:
    return await manager.start(req)


@app.post("/sim/stop")
async def stop_sim() -> dict:
    return await manager.stop()


@app.post("/sim/reset")
def reset_sim(req: ResetRequest) -> dict:
    manager.env.reset(seed=req.seed)
    return {"status": "reset", "seed": req.seed}


@app.post("/sim/step")
async def sim_step(req: StepRequest) -> dict:
    return await manager.step_once(req)


@app.get("/state/current")
def state_current() -> dict:
    return manager.get_current()


@app.get("/state/history")
def state_history(minutes: int = 360) -> list[dict]:
    return manager.get_history(minutes)


@app.post("/recommendations")
async def set_recommendations(req: RecommendationIn) -> dict:
    manager._recommendation = req.values
    await manager.opcua.update_recommendation(req.values)
    return {"status": "ok", "stored": req.values}


@app.get("/recommendations")
def get_recommendations() -> dict:
    return manager._recommendation


@app.get("/sim/evaluate/baseline")
def evaluate_baseline(duration_minutes: int = 1440, seed: int = 42) -> EpisodeResult:
    return manager.evaluate_baseline(duration_minutes=duration_minutes, seed=seed)
