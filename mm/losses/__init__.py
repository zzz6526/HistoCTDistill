__all__ = [
    "SimpleCELoss",
    "SimpleNKDLoss",
    "SimpleViTKDLoss",
    "ConsistentLoss"
]

from mm.losses.consistent_loss import ConsistentLoss
from mm.losses.simple_ce import SimpleCELoss
from mm.losses.simple_nkd import SimpleNKDLoss
from mm.losses.simple_vitkd import SimpleViTKDLoss
