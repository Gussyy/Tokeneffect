import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokeneffect.analysis import e4_heatmaps

for p in e4_heatmaps():
    print(p)
