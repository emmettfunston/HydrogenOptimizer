from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class DataSource(ABC):
    @abstractmethod
    async def get_current(self) -> dict:
        raise NotImplementedError

    @abstractmethod
    async def get_window(self, minutes: int = 360) -> pd.DataFrame:
        raise NotImplementedError
