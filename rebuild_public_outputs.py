"""Rebuild only figures supported by aggregate tables in the public release.

Outputs are written under the ignored build/ directory; tracked publication assets
and the SHA-256 manifest are not modified.
"""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parent
MODULE_PATH = ROOT / "analysis" / "render_publication_figures.py"
spec = importlib.util.spec_from_file_location("render_publication_figures", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.ROOT = ROOT
mod.FIG = ROOT / "build" / "public_figures"
mod.FIG.mkdir(parents=True, exist_ok=True)

def main():
    mod.figure2_detection()
    mod.figure3_injection()
    mod.figure5_transfer()
    mod.supplementary_heatmap()
    mod.supplementary_alpha_thresholds()
    print(f"Rebuilt public-supported figures in {mod.FIG}: Figures 2, 3, 5 and Supplementary Figures S1, S3.")
    print("Figures 1, 4, S2, S4 and S5 remain supplied static assets because their participant-level inputs are not public in this release.")

if __name__ == "__main__":
    main()
