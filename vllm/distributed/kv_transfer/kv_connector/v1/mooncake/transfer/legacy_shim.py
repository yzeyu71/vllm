# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exposes TENT through the classic Transfer Engine API.

The connector calls ``mooncake.engine.TransferEngine`` directly. This shim
keeps those call sites unchanged when ``transfer_engine`` selects TENT.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    MemoryRegion,
    TransferOp,
    TransferState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.factory import (
    create_transfer_backend,
)


class TentEngineShim:
    """The subset of the classic engine API that the connector uses."""

    def __init__(
        self,
        *,
        hostname: str,
        protocol: str,
        device_name: str,
        enable_sleep_mode: bool = False,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self._backend = create_transfer_backend(
            "tent",
            engine_cls=None,
            hostname=hostname,
            protocol=protocol,
            device_name=device_name,
            enable_sleep_mode=enable_sleep_mode,
            overrides=overrides,
        )

    def get_rpc_port(self) -> int:
        return self._backend.rpc_port

    def batch_register_memory(self, base_addrs: list[int], lengths: list[int]) -> int:
        regions = [
            MemoryRegion(int(addr), int(length))
            for addr, length in zip(base_addrs, lengths)
        ]
        self._backend.register_regions(regions)
        return 0

    def batch_unregister_memory(self, base_addrs: list[int]) -> int:
        # TENT unregisters by address; the per-region lengths are unused.
        self._backend.unregister_regions(
            [MemoryRegion(int(addr), 0) for addr in base_addrs]
        )
        return 0

    def batch_transfer_sync_write(
        self,
        peer: str,
        src_addrs: list[int],
        dst_addrs: list[int],
        lengths: list[int],
    ) -> int:
        return self._transfer(peer, TransferOp.WRITE, src_addrs, dst_addrs, lengths)

    def batch_transfer_sync_read(
        self,
        peer: str,
        src_addrs: list[int],
        dst_addrs: list[int],
        lengths: list[int],
    ) -> int:
        return self._transfer(peer, TransferOp.READ, src_addrs, dst_addrs, lengths)

    def _transfer(
        self,
        peer: str,
        op: TransferOp,
        src_addrs: list[int],
        dst_addrs: list[int],
        lengths: list[int],
    ) -> int:
        result = self._backend.transfer_sync_arrays(
            peer,
            op,
            np.ascontiguousarray(src_addrs, dtype=np.uint64),
            np.ascontiguousarray(dst_addrs, dtype=np.uint64),
            np.ascontiguousarray(lengths, dtype=np.uint64),
        )
        return 0 if result.state is TransferState.COMPLETED else -1
