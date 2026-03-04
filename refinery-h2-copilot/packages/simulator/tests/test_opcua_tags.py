from __future__ import annotations

import asyncio

from refinery_schemas.constants import H2_KEY_TAGS
from refinery_sim.opcua_server import RefineryOPCUAServer


def test_opcua_nodes_exist_and_readable() -> None:
    async def _run() -> None:
        server = RefineryOPCUAServer(endpoint="opc.tcp://0.0.0.0:4855/refinery/opcua")
        await server.start(tags=H2_KEY_TAGS, recommendation_fields=["ts"])
        try:
            payload = {
                "H2_Header_Pressure": 15.7,
                "H2_Production_Flow": 10.0,
                "H2_Purity": 0.91,
                "PSA_Recovery": 0.88,
                "H2_Compressor_Load": 0.93,
                "H2_Compressor_Limit_Flag": True,
                "HC_Makeup_H2_Flow": 4.4,
                "DHT_Makeup_H2_Flow": 3.9,
            }
            await server.update_tags(payload)
            assert set(H2_KEY_TAGS).issubset(set(server.tag_nodes.keys()))
            v = await server.tag_nodes["H2_Header_Pressure"].read_value()
            f = await server.tag_nodes["H2_Compressor_Limit_Flag"].read_value()
            assert float(v) > 0.0
            assert bool(f) is True
        finally:
            await server.stop()

    asyncio.run(_run())
