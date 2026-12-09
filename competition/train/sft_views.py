"""Halo's SFT with one image per pass: installs `competition/zoom/views.py`'s forward, then runs Halo's
`scripts/training/sft.py`, unchanged, in this process with the same arguments. A row with K images then trains K
passes through the looped layers. The rows of `rows.py` show one view once per look, and a row that shows two
different views is refused. Run it from the root of the checkout, inside the Halo image:
`python competition/train/sft_views.py competition/train/varloop-views-lora.yaml --report_to=none`"""

import runpy
import sys
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
SFT = CHECKOUT / "scripts" / "training" / "sft.py"
sys.path.insert(0, str(CHECKOUT / "competition" / "zoom"))
import views  # noqa: E402


def run_script(script: Path, argv: list[str]) -> None:
    """`script` as `python <script> <argv>` runs it, in this process."""
    sys.argv = [str(script), *argv]
    runpy.run_path(str(script), run_name="__main__")


def run_sft(argv: list[str]) -> None:
    run_script(SFT, argv)


if __name__ == "__main__":
    views.install()
    views.MESSAGES = "refuse"  # every training row shows one view, once per look
    run_sft(sys.argv[1:])
