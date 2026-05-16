from pathlib import Path

import matplotlib.pyplot as plt

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def save_current_figure(path: Path) -> None:
    """Save the current Matplotlib figure and close it.

    Args:
        path: Destination PNG path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
