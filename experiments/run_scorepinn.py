# Score-PINN (Hu et al., 2024). Minimises the residual of the score PDE and needs
# second derivatives of the network in x, so it is the most expensive method.
#
# python -m experiments.run_scorepinn --d 50 --device cuda:1
# python -m experiments.run_scorepinn --d 50 --no-hard-constraint
# python -m experiments.run_scorepinn --d 50 --time-deriv-mode loop
# python -m experiments.run_scorepinn --d 50 --pilot (only time it, do not train)
#
# If torch.func.jvp does not work with the installed torch, use
# --time-deriv-mode loop. It gives the same result but is slower.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import parse_args # noqa: E402
from run_experiment import run # noqa: E402


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if a != "--pilot"]
    pilot = "--pilot" in sys.argv[1:]

    cfg = parse_args(argv)
    cfg.method = "scorepinn"
    # run_name contains the method, so it is derived again
    cfg.run_name = ""
    cfg.resolve()

    run(cfg, pilot_only=pilot)
