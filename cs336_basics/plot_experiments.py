import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_metrics(experiment_dir):
    csv_path = Path(experiment_dir) / "metrics.csv"

    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_loss(experiment_dir, x_key, x_label, filename):
    experiment_dir = Path(experiment_dir)
    metrics = load_metrics(experiment_dir)

    fig, ax = plt.subplots(figsize=(9, 5))

    for split in ("train", "val"):
        rows = [row for row in metrics if row["split"] == split]

        if not rows:
            continue

        x = [float(row[x_key]) for row in rows]
        y = [float(row["loss"]) for row in rows]

        ax.plot(
            x,
            y,
            marker="o",
            markersize=3,
            label=split
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title(experiment_dir.name)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    output_path = experiment_dir / filename

    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    plot_loss(
        args.experiment_dir,
        x_key="step",
        x_label="Gradient steps",
        filename="loss_vs_steps.png"
    )

    plot_loss(
        args.experiment_dir,
        x_key="elapsed_time",
        x_label="Wall-clock time (seconds)",
        filename="loss_vs_time.png"
    )


if __name__ == "__main__":
    main()