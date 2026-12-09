"""Halo's offline GRPO with one image per pass: installs `competition/zoom/views.py`'s forward (a row of K copies of
one view runs K passes; a row that changes its view is refused), then runs Halo's `scripts/training/grpo/offline.py`,
unchanged, in this process with the same arguments. `--init_adapter=<dir>`, taken off the arguments before Halo
reads them, starts the run's LoRA from a saved adapter (the warm-up's `checkpoint-<N>`) instead of fresh weights:
Halo's own adapter restore copies it into the trainer's adapters once the trainer is built, after checking every key,
shape and the LoRA scaling against the run's. Run it from the root of the checkout, inside the Halo image:
`python competition/train/grpo_views.py competition/train/varloop-grpo-lora.yaml --init_adapter=<dir>
--report_to=none`"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sft_views import CHECKOUT, run_script, views  # noqa: E402

OFFLINE_GRPO = CHECKOUT / "scripts" / "training" / "grpo" / "offline.py"
INIT_FLAG = "--init_adapter="
logger = logging.getLogger(__name__)


def split_init_adapter(argv: list[str]) -> tuple[str | None, list[str]]:
    """`(adapter, the rest)`: the `--init_adapter=<dir>` argument, if any, and every other argument in order."""
    given = [arg for arg in argv if arg.startswith(INIT_FLAG)]
    if len(given) > 1:
        raise SystemExit("--init_adapter is given more than once")
    return (given[0][len(INIT_FLAG):] if given else None), [arg for arg in argv if not arg.startswith(INIT_FLAG)]


def restore_init_adapter(trainer, adapter: str) -> None:
    """The saved adapter copied into the built trainer's LoRA, before the first step builds the optimizer over it."""
    from halo.checkpoint.parallel.adapters import restore_adapters

    restored = restore_adapters(adapter, trainer.model, is_cp_mode=trainer.parallelism_config.is_cp_mode)
    if restored is None:
        raise ValueError(f"--init_adapter={adapter} holds no adapter")
    logger.info(f"Started the LoRA from {restored}")


def install_init_adapter(adapter: str, before=None, after=None) -> None:
    """Halo's `run_trainer`, which `offline.py` imports by name when it runs, restores `adapter` first. `before` and
    `after` (trainer -> None) run around the training, for a check."""
    import halo.entrypoints.script as script

    run_trainer = script.run_trainer

    def run(trainer, context, **kwargs):
        restore_init_adapter(trainer, adapter)
        if before is not None:
            before(trainer)
        result = run_trainer(trainer, context, **kwargs)
        if after is not None:
            after(trainer)
        return result

    script.run_trainer = run


def run_offline_grpo(argv: list[str], before=None, after=None) -> None:
    views.install()
    views.MESSAGES = "refuse"  # every prompt shows one view, once per look
    adapter, argv = split_init_adapter(argv)
    if adapter is not None:
        install_init_adapter(adapter, before, after)
    elif before is not None or after is not None:
        raise ValueError("a check around the training needs --init_adapter")
    run_script(OFFLINE_GRPO, argv)


if __name__ == "__main__":
    run_offline_grpo(sys.argv[1:])
