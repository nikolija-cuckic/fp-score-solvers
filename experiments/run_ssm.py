# Sliced score matching (Song et al., 2020). Needs only samples from p_t and one
# derivative of the network in x.
#
# python -m experiments.run_ssm --d 50 --device cuda:0
# python -m experiments.run_ssm --d 50 --n-projections 4
# python -m experiments.run_ssm --d 50 --pilot (only time it, do not train)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import parse_args # noqa: E402
from run_experiment import run # noqa: E402


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if a != "--pilot"]
    pilot = "--pilot" in sys.argv[1:]

    cfg = parse_args(argv)
    cfg.method = "ssm"
    # run_name contains the method, so it is derived again
    cfg.run_name = ""
    cfg.resolve()

    run(cfg, pilot_only=pilot)
