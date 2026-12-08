# Training loop shared by all methods, only the loss differs.
# Adam with step decay of the learning rate, as in Hu et al. (2024).

from __future__ import annotations

import copy
import time

import torch

from validation import validation_error


# Trains one network. The model must already be seeded and on the right device.
# loss_fn(model, problem, cfg) returns (loss, parts).
# val_set is an optional (x, t) pair for early stopping. If early stopping runs, the
# returned model has the best validation weights, not the last ones.
# Returns the model, the training history and the validation history.
def train_model(model, problem, cfg, loss_fn, val_set=None, log_fn=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_init)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_decay_every, gamma=cfg.lr_decay
    )

    do_es = cfg.early_stopping and val_set is not None

    history = []
    val_history = []
    best_val = float("inf")
    best_state = None
    best_step = -1
    patience_left = cfg.es_patience
    stopped_early = False

    model.train()
    t_start = time.time()

    for step in range(cfg.n_epochs):
        loss, parts = loss_fn(model, problem, cfg)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        optimizer.step()
        scheduler.step()

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"loss became {loss.item()} at step {step}. "
                f"For SM this usually means t_min is too small: the conditional score "
                f"target grows like 1/t as t -> 0. Current t_min = {cfg.t_min}."
            )

        if step % cfg.log_every == 0 or step == cfg.n_epochs - 1:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "lr": scheduler.get_last_lr()[0],
                "elapsed_s": time.time() - t_start,
                **{k: float(v) for k, v in parts.items()},
            }
            history.append(record)
            if log_fn is not None:
                log_fn(record)

        if do_es and (step + 1) % cfg.es_check_every == 0:
            v_err = validation_error(model, problem, *val_set)
            val_history.append({"step": step + 1, "val_rel_l2": v_err})

            # Counts as an improvement only if it drops by at least es_rel_tol
            if v_err < best_val * (1.0 - cfg.es_rel_tol):
                best_val = v_err
                best_step = step + 1
                best_state = copy.deepcopy(model.state_dict())
                patience_left = cfg.es_patience
            else:
                patience_left -= 1

            if step + 1 >= cfg.es_warmup and patience_left <= 0:
                stopped_early = True
                if log_fn is not None:
                    log_fn({
                        "step": step + 1, "event": "early_stop",
                        "best_val_rel_l2": best_val, "best_step": best_step,
                    })
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    if val_history:
        val_history.append({
            "summary": True,
            "best_val_rel_l2": best_val,
            "best_step": best_step,
            "stopped_early": stopped_early,
            "total_steps": step + 1,
        })

    return model, history, val_history


# Median time per optimiser step, used to estimate the cost of a run before it starts.
# The first 5 steps are skipped as warmup.
def estimate_step_time(model, problem, cfg, loss_fn, n_steps: int = 20) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_init)
    times = []

    for _ in range(n_steps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()

        loss, _ = loss_fn(model, problem, cfg)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.time() - t0)

    warm = times[5:] if len(times) > 5 else times
    warm = sorted(warm)
    return warm[len(warm) // 2]
