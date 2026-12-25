"""Launch Anima LoRA with unbounded, dynamically scheduled CPU AdamW."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "moss_ada"))
    from fusion import launch
    launch(anima=True)
