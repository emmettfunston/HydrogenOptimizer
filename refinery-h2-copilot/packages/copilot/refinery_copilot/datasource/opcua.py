from __future__ import annotations

from typing import Any

import httpx
import pandas as pd
from asyncua import Client

from .base import DataSource


class OPCUADataSource(DataSource):
    def __init__(self, opcua_url: str, simulator_api_url: str):
        self.opcua_url = opcua_url
        self.simulator_api_url = simulator_api_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=20)

    async def _read_opcua_current(self) -> dict[str, Any]:
        tags = [
            "H",
            "P",
            "C_total",
            "C_cr",
            "C_ht",
            "H_min",
            "H_max",
            "a_cr",
            "a_ht",
            "f_hx",
            "s_cr",
            "s_ht",
            "F_cr",
            "F_ht",
            "S_true",
            "S_spec",
            "Pi",
            "E",
            "pen_H2",
            "pen_spec",
            "pen_give",
            "H2_Header_Pressure",
            "H2_Production_Flow",
            "H2_Purity",
            "PSA_Recovery",
            "H2_Compressor_Load",
            "H2_Compressor_Limit_Flag",
            "HC_Makeup_H2_Flow",
            "DHT_Makeup_H2_Flow",
            "H2_Purge_Flow",
            "H2_scarcity",
            "offspec",
            "constraint_hit",
        ]
        out: dict[str, Any] = {}
        async with Client(url=self.opcua_url) as client:
            for t in tags:
                try:
                    node = await client.nodes.root.get_child(["0:Objects", "2:RefinerySim", "2:tags", f"2:{t}"])
                    out[t] = await node.read_value()
                except Exception:
                    out[t] = None
        return out

    async def get_current(self) -> dict:
        try:
            cur = await self._read_opcua_current()
            # use simulator timestamp/minute for compatibility
            state = (await self._client.get(f"{self.simulator_api_url}/state/current")).json()
            state.update({k: v for k, v in cur.items() if v is not None})
            return state
        except Exception:
            try:
                return (await self._client.get(f"{self.simulator_api_url}/state/current")).json()
            except Exception:
                return {}

    async def get_window(self, minutes: int = 360) -> pd.DataFrame:
        # For historical windows, use simulator API history as a historian-like source.
        try:
            res = await self._client.get(f"{self.simulator_api_url}/state/history", params={"minutes": minutes})
            data = res.json()
        except Exception:
            return pd.DataFrame()
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        if "ts" in df.columns:
            df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
            df = df.sort_values("ts")
        return df
