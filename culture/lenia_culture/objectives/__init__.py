"""What culture looks for: each objective scores a world from its samples."""

from .base import Objective, Score
from .division import Division
from .glider import Glider
from .pulsation import Pulsation

OBJECTIVES: dict[str, type[Objective]] = {
    "glider": Glider,
    "division": Division,
    "pulsation": Pulsation,
}

__all__ = ["OBJECTIVES", "Division", "Glider", "Objective", "Pulsation", "Score"]
