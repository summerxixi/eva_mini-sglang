from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from minisgl.layers import BaseOP

if TYPE_CHECKING:
    import torch


class BaseLLMModel(ABC, BaseOP):
    @abstractmethod
    def forward(self) -> torch.Tensor: ...

    def forward_hidden(self) -> torch.Tensor:
        """Forward pass that returns the last hidden state (before lm_head).
        Subclasses may override when lm_head offload is enabled.
        Default implementation calls forward() which includes lm_head."""
        return self.forward()
