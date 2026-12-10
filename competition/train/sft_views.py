"""Halo's SFT with one image per pass: installs `competition/zoom/views.py`'s forward, then runs Halo's
`scripts/training/sft.py`, unchanged, in this process with the same arguments. A row with K images then trains K
passes through the looped layers. The rows of `rows.py` show one view once per look, and a row that shows two
different views is refused.

`--init_adapter=<dir>`, taken off the arguments before Halo reads them, starts the run's LoRA from a saved adapter
(the warm-up's `checkpoint-<N>`) instead of fresh weights: Halo's own adapter restore copies it into the trainer's
adapters once the trainer is built, after checking every key, shape and the LoRA scaling against the run's. A run
that resumes its own checkpoint (`--resume_from_checkpoint`) restores that checkpoint's adapter and not this one.
`grpo_views.py` runs Halo's offline GRPO the same way. Run it from the root of the checkout, inside the Halo image:
`python competition/train/sft_views.py competition/train/varloop-views-lora.yaml [--init_adapter=<dir>]
--report_to=none`"""

import logging
import runpy
import sys
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
SFT = CHECKOUT / "scripts" / "training" / "sft.py"
INIT_FLAG = "--init_adapter="
sys.path.insert(0, str(CHECKOUT / "competition" / "zoom"))
import views  # noqa: E402

logger = logging.getLogger(__name__)


def run_script(script: Path, argv: list[str]) -> None:
    """`script` as `python <script> <argv>` runs it, in this process."""
    sys.argv = [str(script), *argv]
    runpy.run_path(str(script), run_name="__main__")


def run_sft(argv: list[str]) -> None:
    run_script(SFT, argv)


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
    """Halo's `run_trainer`, which the training script imports by name when it runs, first restores `adapter`, unless
    the run resumes a checkpoint of its own, whose adapter the resume restores. `before` and `after` (trainer ->
    None) run around the training, for a check."""
    import halo.entrypoints.script as script

    run_trainer = script.run_trainer

    def run(trainer, context, **kwargs):
        if context.resume_checkpoint is None:
            restore_init_adapter(trainer, adapter)
        else:
            logger.info(f"Resuming {context.resume_checkpoint}: its own adapter is restored, not {adapter}")
        if before is not None:
            before(trainer)
        result = run_trainer(trainer, context, **kwargs)
        if after is not None:
            after(trainer)
        return result

    script.run_trainer = run


def run_with_views(script: Path, argv: list[str], before=None, after=None) -> None:
    """`script` with one image per pass, every row showing one view, and the LoRA started from `--init_adapter`."""
    views.install()
    views.MESSAGES = "refuse"  # every row shows one view, once per look
    adapter, argv = split_init_adapter(argv)
    if adapter is not None:
        install_init_adapter(adapter, before, after)
    elif before is not None or after is not None:
        raise ValueError("a check around the training needs --init_adapter")
    run_script(script, argv)


if __name__ == "__main__":
    run_with_views(SFT, sys.argv[1:])
