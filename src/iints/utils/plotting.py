from __future__ import annotations

from typing import Iterable, List, Optional
import warnings


IINTS_BLUE = "#00798c"
IINTS_RED = "#d1495b"
IINTS_ORANGE = "#f4a261"
IINTS_TEAL = "#2a9d8f"
IINTS_NAVY = "#264653"
IINTS_GOLD = "#e9c46a"


def apply_plot_style(
    dpi: int = 150,
    font_scale: float = 1.1,
    palette: Optional[Iterable[str]] = None,
) -> List[str]:
    """
    Apply IINTS paper-ready plotting defaults (Matplotlib, with optional Seaborn/SciencePlots).

    Returns the palette used.
    """
    try:
        from cycler import cycler
        import matplotlib as mpl
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Plot styling requires matplotlib.") from exc

    colors = list(
        palette
        if palette is not None
        else [IINTS_BLUE, IINTS_RED, IINTS_ORANGE, IINTS_TEAL, IINTS_NAVY, IINTS_GOLD]
    )

    sns_applied = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            import scienceplots  # noqa: F401

            plt.style.use(["science", "nature", "no-latex"])
        except Exception:
            pass
        try:
            import seaborn as sns

            sns.set_theme(context="paper", style="whitegrid", palette=colors, font_scale=font_scale)
            sns_applied = True
        except Exception:
            sns_applied = False

    if not sns_applied:
        mpl.rcParams.update(
            {
                "axes.facecolor": "white",
                "figure.facecolor": "white",
                "axes.grid": True,
                "grid.color": "#e5e7eb",
                "grid.alpha": 0.7,
                "axes.prop_cycle": cycler(color=colors),
                "font.size": 10.0 * float(font_scale),
            }
        )

    mpl.rcParams.update(
        {
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Computer Modern Roman"],
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Scientific styles can enable mathtext tick formatting. Some
            # Matplotlib/macOS combinations then try to parse empty ticklabels
            # during tight_layout(), which can abort report generation.
            "axes.formatter.use_mathtext": False,
            "text.usetex": False,
        }
    )
    return colors
