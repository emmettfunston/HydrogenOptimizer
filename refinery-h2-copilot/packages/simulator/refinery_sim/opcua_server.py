from __future__ import annotations

import asyncio
from typing import Any

from asyncua import Server, ua
from refinery_schemas.constants import BOOLEAN_TAGS


class RefineryOPCUAServer:
    def __init__(self, endpoint: str = "opc.tcp://0.0.0.0:4840/refinery/opcua"):
        self.endpoint = endpoint
        self.server = Server()
        self.idx: int | None = None
        self.tag_nodes: dict[str, Any] = {}
        self.reco_nodes: dict[str, Any] = {}
        self.tag_types: dict[str, ua.VariantType] = {}
        self._started = False
        self._lock = asyncio.Lock()

    async def start(self, tags: list[str], recommendation_fields: list[str]) -> None:
        await self.server.init()
        self.server.set_endpoint(self.endpoint)
        self.server.set_server_name("Refinery Hydrogen Simulator OPC-UA")
        self.idx = await self.server.register_namespace("RefinerySim")

        objects = self.server.nodes.objects
        root = await objects.add_object(self.idx, "RefinerySim")
        tags_obj = await root.add_object(self.idx, "tags")
        rec_obj = await root.add_object(self.idx, "recommendations")

        for tag in tags:
            vartype = ua.VariantType.Boolean if tag in BOOLEAN_TAGS else ua.VariantType.Double
            default = False if vartype == ua.VariantType.Boolean else 0.0
            node = await tags_obj.add_variable(self.idx, tag, ua.Variant(default, vartype))
            await node.set_writable()
            self.tag_nodes[tag] = node
            self.tag_types[tag] = vartype

        for field in recommendation_fields:
            node = await rec_obj.add_variable(
                self.idx,
                field,
                ua.Variant("", ua.VariantType.String),
            )
            await node.set_writable()
            self.reco_nodes[field] = node

        await self.server.start()
        self._started = True

    async def update_tags(self, values: dict[str, Any]) -> None:
        if not self._started:
            return
        async with self._lock:
            for k, v in values.items():
                if k not in self.tag_nodes:
                    continue
                variant_type = self.tag_types.get(k, ua.VariantType.Double)
                if v is None:
                    val = False if variant_type == ua.VariantType.Boolean else 0.0
                else:
                    val = bool(v) if variant_type == ua.VariantType.Boolean else float(v)
                await self.tag_nodes[k].write_value(ua.Variant(val, variant_type))

    async def update_recommendation(self, values: dict[str, Any]) -> None:
        if not self._started:
            return
        async with self._lock:
            for k, v in values.items():
                if k in self.reco_nodes:
                    await self.reco_nodes[k].write_value(str(v))

    async def stop(self) -> None:
        if self._started:
            await self.server.stop()
            self._started = False
