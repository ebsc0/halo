"""Halo's offline GRPO with one image per pass: installs `competition/zoom/views.py`'s forward (a row of K copies of
one view runs K passes; a row that changes its view is refused), then runs Halo's `scripts/training/grpo/offline.py`,
unchanged, in this process with the same arguments. `--init_adapter=<dir>` starts the LoRA from a saved adapter, as
in `sft_views.py`, which holds the code both share. Run it from the root of the checkout, inside the Halo image:
`python competition/train/grpo_views.py competition/train/varloop-grpo-lora.yaml --init_adapter=<dir>
--report_to=none`"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sft_views import CHECKOUT, restore_init_adapter, run_with_views  # noqa: E402

OFFLINE_GRPO = CHECKOUT / "scripts" / "training" / "grpo" / "offline.py"
__all__ = ["restore_init_adapter", "run_offline_grpo"]


def run_offline_grpo(argv: list[str], before=None, after=None) -> None:
    run_with_views(OFFLINE_GRPO, argv, before, after)


if __name__ == "__main__":
    run_offline_grpo(sys.argv[1:])
