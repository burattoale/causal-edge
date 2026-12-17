"""Causal Edge: edge-offloading game and its MACIDs.

model: parameters and utilities; game: NE, social optimum, price, efficiency,
BR dynamics; scm: do-calculus; macid: PyCID diagrams (needs pycid).
"""

from .model import Params
from . import scm
from .game import (
    welfare,
    welfare_poly,
    social_value,
    nash_equilibrium,
    social_optimum,
    social_optimum_continuous,
    optimal_price,
    efficiency,
    efficiency_loss,
    efficiency_loss_exact,
    efficiency_loss_identity,
    best_response_dynamics,
    summarize,
)

__all__ = [
    "Params",
    "welfare",
    "welfare_poly",
    "social_value",
    "nash_equilibrium",
    "social_optimum",
    "social_optimum_continuous",
    "optimal_price",
    "efficiency",
    "efficiency_loss",
    "efficiency_loss_exact",
    "efficiency_loss_identity",
    "best_response_dynamics",
    "summarize",
    "scm",
]

__version__ = "1.1.0"
