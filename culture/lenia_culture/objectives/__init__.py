"""What culture looks for: each objective scores a world from its samples."""

from .base import Objective, Score
from .glider import Glider

OBJECTIVES: dict[str, type[Objective]] = {"glider": Glider}

__all__ = ["OBJECTIVES", "Glider", "Objective", "Score"]
