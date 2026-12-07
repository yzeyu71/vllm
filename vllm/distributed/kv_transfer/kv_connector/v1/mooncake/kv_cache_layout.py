# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache layout hooks used when registering Mooncake transfer regions.

The connector has to turn one layer's KV cache into the set of tensors whose
storages it pins. CUDA hands over a single packed tensor per layer, while other
platforms may keep K and V in separate tensors. This module keeps that
difference out of the connector: a platform returns a layout implementation,
and the connector walks whatever tensors it yields.
"""

from collections.abc import Iterable
from typing import Any, Protocol

import torch

from vllm.platforms import current_platform


class KVCacheLayout(Protocol):
    """Describes how one layer's KV cache maps to registered tensors."""

    def iter_layer_tensors(self, layer_name: str, cache: Any) -> Iterable[torch.Tensor]:
        """Yields the tensors that make up one layer's cache."""

    def block_length(self, layer_spec: Any, tensor: torch.Tensor) -> int | None:
        """Bytes of one physical block in ``tensor``.

        Returning ``None`` keeps the connector's spec-driven length rule.
        """


class DefaultKVCacheLayout:
    """Caches that carry one packed tensor per layer, as on CUDA."""

    def iter_layer_tensors(self, layer_name: str, cache: Any) -> Iterable[torch.Tensor]:
        return (cache,)

    def block_length(self, layer_spec: Any, tensor: torch.Tensor) -> int | None:
        return None


class SplitKVCacheLayout:
    """Caches that keep K and V in separate tensors, as on Ascend."""

    def iter_layer_tensors(self, layer_name: str, cache: Any) -> Iterable[torch.Tensor]:
        if isinstance(cache, (tuple, list)):
            return tuple(cache)
        return (cache,)

    def block_length(self, layer_spec: Any, tensor: torch.Tensor) -> int | None:
        # A split tensor holds only part of a layer page, so the spec page size
        # is not its block length.
        return tensor.stride(0) * tensor.element_size()


def get_kv_cache_layout() -> KVCacheLayout:
    """Picks the layout for the active platform."""
    hook = getattr(current_platform, "get_kv_cache_layout", None)
    if callable(hook):
        return hook()
    if getattr(current_platform, "device_type", "") == "npu":
        return SplitKVCacheLayout()
    return DefaultKVCacheLayout()
