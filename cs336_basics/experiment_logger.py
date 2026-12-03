import csv
import json
import time
from pathlib import Path
from datetime import datetime


class ExperimentLogger:
    def __init__(self, experiment_name, config, base_dir="experiments"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        self.exp_dir = Path(base_dir) / f"{experiment_name}_{timestamp}"
        self.exp_dir.mkdir(parents=True, exist_ok=False)

        with open(self.exp_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, default=str)

        self.csv_path = self.exp_dir / "metrics.csv"
        self.fieldnames = [
            "step",
            "split",
            "loss",
            "tokens",
            "train_time",
            "lr",
            "throughput",
            "elapsed_time",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

        self.start_time = time.perf_counter()

    def log(self, step, split, loss, tokens, train_time, lr=None, throughput=None):
        elapsed_time = time.perf_counter() - self.start_time

        row = {
            "step": step,
            "split": split,
            "loss": loss,
            "tokens": tokens,
            "train_time": train_time,
            "lr": lr,
            "throughput": throughput,
            "elapsed_time": elapsed_time,
        }
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)

    def finish(self, summary):
        summary_data = dict(summary)
        summary_data.setdefault("total_elapsed_time", time.perf_counter() - self.start_time)

        with open(self.exp_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2, default=str)