"""Output locations: figure tables in <root>/figures/data, scalars in <root>/results."""
import os

PAPER_DIR = "."
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def figdata(root: str = ROOT) -> str:
    return os.path.normpath(os.path.join(root, PAPER_DIR, "figures", "data"))
