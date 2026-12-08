# Figures for the per run training curves and the cross run comparisons.
# Each method has its own colour, marker and line style, so the figures also work in
# grayscale. Errors are plotted on log axes.

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from evaluate import collect_results


METHOD_STYLE = {
    "sm": {"label": "DSM", "color": "#2a78d6", "marker": "o", "ls": "-"},
    "ssm": {"label": "SSM", "color": "#1baf7a", "marker": "s", "ls": "--"},
    "scorepinn": {"label": "Score-PINN", "color": "#e34948", "marker": "^", "ls": "-."},
}

INK_PRIMARY = "#0b0b0b"
INK_MUTED = "#898781"
GRID = "#e1e0d9"


def _apply_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": INK_PRIMARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK_PRIMARY,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "legend.frameon": False,
    })


def _grid(ax):
    ax.grid(True, which="major", alpha=0.7)
    ax.set_axisbelow(True)


def _fig_dir(out_dir="results") -> Path:
    p = Path(out_dir) / "figures"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _style_for(method):
    return METHOD_STYLE.get(
        method, {"label": method, "color": INK_MUTED, "marker": "x", "ls": ":"}
    )


# Relative L2 score error against dimension, one line per method. The relative error
# is used because ||s_t(x)||^2 grows with d.
def plot_error_vs_dimension(summaries, hard_constraint=True, out_dir="results"):
    _apply_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.6))

    rows = [s for s in summaries if s["hard_constraint"] == hard_constraint]
    if not rows:
        plt.close(fig)
        return None

    for method in ("sm", "ssm", "scorepinn"):
        pts = sorted((s["d"], s["mean_relative_l2"]) for s in rows if s["method"] == method)
        if not pts:
            continue
        st = _style_for(method)
        ds, errs = zip(*pts)
        ax.plot(
            ds, errs, color=st["color"], marker=st["marker"], ls=st["ls"], label=st["label"]
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Dimenzija d")
    ax.set_ylabel("Relativna L2 greska skora")
    hc = "sa ogranicenjem" if hard_constraint else "bez ogranicenja"
    ax.set_title(f"Greska skora prema dimenziji ({hc})", loc="left")
    ax.legend()
    _grid(ax)

    name = f"error_vs_dimension_{'hc' if hard_constraint else 'nohc'}.png"
    path = _fig_dir(out_dir) / name
    fig.savefig(path)
    plt.close(fig)
    return path


# Epistemic variance against score error, one point per run. Points on the diagonal
# mean the disagreement of the members matches their error. Points far below it are
# runs where the members agree but are wrong.
# Colour encodes the dimension and marker shape encodes the method.
def plot_variance_vs_error(summaries, out_dir="results"):
    _apply_style()
    fig, ax = plt.subplots(figsize=(8.4, 4.2))

    if not summaries:
        plt.close(fig)
        return None

    ax.set_xscale("log")
    ax.set_yscale("log")

    # Light to dark as d grows
    dim_color = {
        10: "#e88cbb", 50: "#df5a72", 100: "#b23178", 200: "#6f2b8c", 1000: "#33184f",
    }

    def dcolor(d):
        return dim_color.get(d, "#2a78d6")

    for method in ("sm", "ssm", "scorepinn"):
        st = _style_for(method)
        for s in (r for r in summaries if r["method"] == method):
            ax.scatter(
                [s["mean_score_error"]], [s["mean_epistemic_variance"]],
                s=95, marker=st["marker"], facecolors=dcolor(s["d"]),
                edgecolors=INK_PRIMARY, linewidths=0.8, zorder=3,
            )

    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], color=INK_MUTED, ls=":", lw=1.2, zorder=1)
    ax.text(
        hi, hi, "varijansa = greska", color=INK_MUTED, fontsize=8, ha="right", va="bottom"
    )

    ax.set_xlabel("Greska skora")
    ax.set_ylabel("Epistemicka varijansa")

    # One legend for the method (grey markers) and one for the dimension (colours)
    from matplotlib.lines import Line2D
    model_handles = [
        Line2D(
            [0], [0], marker=_style_for(m)["marker"], linestyle="none",
            markerfacecolor="#b8b7b0", markeredgecolor=INK_PRIMARY,
            markersize=9, label=_style_for(m)["label"],
        )
        for m in ("sm", "ssm", "scorepinn")
    ]
    dim_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none",
            markerfacecolor=dcolor(d), markeredgecolor=INK_PRIMARY,
            markersize=9, label=f"$d={d}$",
        )
        for d in sorted(dim_color)
    ]
    model_leg = ax.legend(handles=model_handles, loc="upper left", frameon=False, title="Model")
    ax.add_artist(model_leg)
    ax.legend(
        handles=dim_handles, loc="lower right", frameon=False,
        title="Dimenzija", labelspacing=0.7, handletextpad=0.6,
    )

    _grid(ax)

    path = _fig_dir(out_dir) / "variance_vs_error.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# KL and W2 against score error, for every (run, time) pair. Points where the implied
# Gaussian is invalid or the learned score is too nonlinear are left out, and their
# number is written under the figure.
def plot_score_vs_density_error(summaries, out_dir="results"):
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))

    dropped = 0
    for ax, key, name in (
        (axes[0], "kl", "KL divergencija"),
        (axes[1], "w2", "Wassersteinova udaljenost W2"),
    ):
        for method in ("sm", "ssm", "scorepinn"):
            xs, ys = [], []
            for s in (r for r in summaries if r["method"] == method):
                for pt in s["per_time"]:
                    val = pt[key]
                    # val == val is False for NaN
                    usable = (
                        pt["implied_gaussian_valid"]
                        and pt["linearity_residual"] < 0.1
                        and val == val
                        and val > 0
                    )
                    if usable:
                        xs.append(pt["score_error"])
                        ys.append(val)
                    elif key == "kl":
                        dropped += 1
            if not xs:
                continue
            st = _style_for(method)
            ax.scatter(
                xs, ys, s=22, marker=st["marker"], alpha=0.75,
                facecolors="none", edgecolors=st["color"], linewidths=1.4,
                label=st["label"], zorder=3,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Greska skora")
        ax.set_ylabel(name)
        _grid(ax)

    axes[0].set_title("Greska skora i greska gustine", loc="left")
    axes[0].legend(loc="upper left")
    if dropped:
        fig.text(
            0.5, -0.04,
            f"Izostavljeno tacaka: {dropped}. Nauceni skor je previse "
            f"nelinearan da bi procena gustine pomocu Gausove "
            f"raspodele bila pouzdana.",
            ha="center", fontsize=8, color=INK_MUTED,
        )

    path = _fig_dir(out_dir) / "score_vs_density_error.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# n tick positions spaced geometrically over the data range. The default log locator
# only puts ticks at powers of ten, so data inside one decade gets no labels.
def _explicit_ticks(values, n=6):
    lo, hi = float(min(values)), float(max(values))
    if lo <= 0:
        lo = min(v for v in values if v > 0)
    if hi <= lo:
        return np.array([lo])
    return np.geomspace(lo, hi, num=n)


# Training loss against step, one line per member.
# The SM and Score-PINN losses are never negative. The SSM loss can be negative,
# because the integration by parts drops a constant, so use "linear" or "symlog" for it.
def plot_training_curves(histories, cfg, out_dir="results", yscale="linear"):
    _apply_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.4))

    st = _style_for(cfg.method)
    for m, hist in enumerate(histories):
        steps = [h["step"] for h in hist]
        losses = [h["loss"] for h in hist]
        ax.plot(
            steps, losses, color=st["color"], alpha=0.55, lw=1.3,
            label=f"{st['label']} clanovi" if m == 0 else None,
        )

    ax.set_xlabel("Korak optimizacije")
    ax.set_ylabel("Trening gubitak")
    ax.set_title(
        f"Tok treninga, {st['label']} ($d = {cfg.d}$, $M = {cfg.n_ensemble}$)", loc="left"
    )

    all_losses = [h["loss"] for hist in histories for h in hist]
    fmt = mticker.FuncFormatter(lambda v, _: f"{v:.3g}")

    if yscale == "linear":
        pass
    elif yscale == "log":
        if any(v <= 0 for v in all_losses):
            raise ValueError(
                f"yscale='log' requires a strictly positive loss, but "
                f"{cfg.method} went non-positive in this run. Use 'symlog' or "
                f"'linear' instead."
            )
        ax.set_yscale("log")
        ax.set_yticks(_explicit_ticks(all_losses))
        ax.yaxis.set_major_formatter(fmt)
    elif yscale == "symlog":
        pos = [v for v in all_losses if v > 0]
        neg = [-v for v in all_losses if v < 0]
        linthresh = min(pos + neg) if (pos or neg) else 1e-3
        ax.set_yscale("symlog", linthresh=max(linthresh, 1e-8))
        ticks = list(_explicit_ticks(pos)) if pos else []
        ticks += list(-_explicit_ticks(neg)) if neg else []
        if ticks:
            ax.set_yticks(sorted(ticks))
            ax.yaxis.set_major_formatter(fmt)
    else:
        raise ValueError(f"yscale must be 'linear', 'log' or 'symlog', got {yscale!r}")

    ax.legend()
    _grid(ax)

    path = _fig_dir(out_dir) / f"training_{cfg.run_name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# True score error on the validation set during training, one line per member.
# This shows progress better than the training loss, which is very noisy for SM.
# The star marks the best step of each member, the weights that were kept.
def plot_validation_curves(val_histories, cfg, out_dir="results"):
    _apply_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    st = _style_for(cfg.method)

    all_vals = []
    any_data = False
    for m, vh in enumerate(val_histories):
        checks = [r for r in vh if not r.get("summary")]
        if not checks:
            continue
        any_data = True
        steps = [r["step"] for r in checks]
        errs = [r["val_rel_l2"] for r in checks]
        all_vals += errs
        ax.plot(
            steps, errs, color=st["color"], alpha=0.55, lw=1.3,
            marker="o", markersize=3,
            label=f"{st['label']} clanovi" if m == 0 else None,
        )
        summary = next((r for r in vh if r.get("summary")), None)
        if summary and summary.get("best_step") is not None:
            ax.plot(
                [summary["best_step"]], [summary["best_val_rel_l2"]],
                marker="*", markersize=12, color=st["color"],
                markeredgecolor="white", markeredgewidth=0.6, zorder=5,
            )

    if not any_data:
        plt.close(fig)
        return None

    ax.set_xlabel("Korak optimizacije")
    ax.set_ylabel("Validaciona greska (relativna L2)")
    ax.set_title(
        f"Validaciona greska, {st['label']} ($d = {cfg.d}$, $M = {cfg.n_ensemble}$)",
        loc="left",
    )
    ax.set_yscale("log")
    ax.set_yticks(_explicit_ticks(all_vals))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.3g}"))
    ax.legend()
    _grid(ax)
    ax.text(
        0.97, 0.96, "* = najbolji sacuvani parametri", transform=ax.transAxes,
        ha="right", va="top", fontsize=8, color=INK_MUTED,
    )

    path = _fig_dir(out_dir) / f"validation_{cfg.run_name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Paired bars for the same method and dimension with and without the hard constraint.
# Filled bars use the hard constraint, hatched bars the plain network.
def plot_hard_constraint_effect(summaries, out_dir="results"):
    _apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))

    pairs = {}
    for s in summaries:
        pairs.setdefault((s["method"], s["d"]), {})[s["hard_constraint"]] = s["mean_relative_l2"]
    complete = {k: v for k, v in pairs.items() if True in v and False in v}
    if not complete:
        plt.close(fig)
        return None

    keys = sorted(complete, key=lambda k: (k[0], k[1]))
    width = 0.38

    for i, k in enumerate(keys):
        method, _ = k
        st = _style_for(method)
        ax.bar(
            i - width / 2, complete[k][True], width, color=st["color"],
            label="sa ogranicenjem" if i == 0 else None, zorder=3,
        )
        ax.bar(
            i + width / 2, complete[k][False], width, facecolor="none",
            edgecolor=st["color"], linewidth=1.6, hatch="///",
            label="bez ogranicenja" if i == 0 else None, zorder=3,
        )

    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{_style_for(m)['label']}\n$d={d}$" for m, d in keys], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("Relativna L2 greska skora")
    ax.set_title("Uticaj tvrdog ogranicenja", loc="left")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_axisbelow(True)

    path = _fig_dir(out_dir) / "hard_constraint_effect.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Rebuilds all cross run figures from results/checkpoints/*/evaluation.json
def plot_all(out_dir="results"):
    summaries = collect_results(out_dir)
    if not summaries:
        print(
            f"No evaluation.json found under {out_dir}/checkpoints/. "
            f"Train and evaluate at least one run first."
        )
        return []

    written = [
        plot_error_vs_dimension(summaries, hard_constraint=True, out_dir=out_dir),
        plot_error_vs_dimension(summaries, hard_constraint=False, out_dir=out_dir),
        plot_variance_vs_error(summaries, out_dir=out_dir),
        plot_score_vs_density_error(summaries, out_dir=out_dir),
        plot_hard_constraint_effect(summaries, out_dir=out_dir),
    ]
    written = [w for w in written if w is not None]

    print(f"Wrote {len(written)} figures from {len(summaries)} run(s):")
    for w in written:
        print(f"  {w}")
    return written


if __name__ == "__main__":
    plot_all()
