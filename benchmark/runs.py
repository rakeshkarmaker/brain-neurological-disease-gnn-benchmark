"""Allocate and select self-contained notebook runs."""

from dataclasses import dataclass
from datetime import datetime
import json
from os import fdopen, getenv
from pathlib import Path
import re
from shutil import copyfile
from tempfile import mkstemp

from config.paths import BASE_DIR, RUNS_DIR

RUN_NAME = re.compile(r"(\d{4,})_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")
DEFAULT_SEED = 42


def write_json(path, payload):
    """Publish a JSON artifact atomically, including on Windows."""
    descriptor, filename = mkstemp(dir=path.parent)
    temporary = Path(filename)
    try:
        with fdopen(descriptor, mode="w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Run:
    directory: Path

    @property
    def data(self):
        return self.directory / "data"

    @property
    def figures(self):
        return self.directory / "figures"

    @property
    def reports(self):
        return self.directory / "reports"

    @property
    def models(self):
        return self.directory / "models"

    @property
    def checkpoints(self):
        return self.directory / "checkpoints"

    @property
    def clinical_path(self):
        return self.data / "oasis_processed_metadata.csv"

    @property
    def graph_path(self):
        return self.data / "oasis_labeled_graphs.pt"

    @property
    def is_complete(self):
        return (self.directory / "completed.json").is_file()

    @property
    def settings(self):
        return json.loads((self.directory / "run.json").read_text(encoding="utf-8"))

    @property
    def includes_ablations(self):
        return self.settings.get("term_hacl", False)

    def require_open(self, *, preparing=False):
        if self.is_complete:
            raise RuntimeError(f"Run {self.directory.name} is complete. Start a new run in 00_setup.ipynb.")
        if preparing and (self.reports / "split_manifest.json").exists():
            raise RuntimeError("Training has started for this run. Start a new run to rebuild its inputs.")


def start_run(*, term_hacl=False, split_seed=DEFAULT_SEED, train_seed=DEFAULT_SEED):
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in (split_seed, train_seed)):
        raise ValueError("Split and training seeds must be integers from 0 through 2**32 - 1.")
    root = Path(RUNS_DIR)
    sequence = root / ".sequence"
    sequence.mkdir(parents=True, exist_ok=True)
    used = [int(path.name) for path in sequence.iterdir() if path.name.isascii() and path.name.isdecimal()]
    used.extend(int(match[1]) for path in root.iterdir() if (match := RUN_NAME.fullmatch(path.name)))
    number = max(used, default=0) + 1
    while True:
        try:
            (sequence / str(number)).touch(exist_ok=False)
        except FileExistsError:
            number += 1
        else:
            break

    now = datetime.now().astimezone()
    run = Run(root / f"{number:04d}_{now:%Y-%m-%d_%H-%M-%S}")
    run.directory.mkdir()
    for directory in (run.data, run.figures, run.reports, run.models, run.checkpoints):
        directory.mkdir()
    copyfile(Path(BASE_DIR) / "environment.yml", run.directory / "environment.yml")
    write_json(run.directory / "run.json", {
        "number": number, "started_at": now.isoformat(), "term_hacl": term_hacl,
        "split_seed": split_seed, "train_seed": train_seed,
    })
    return run


def select_run(*, writable=True):
    root = Path(RUNS_DIR)
    run_id = getenv("OASIS_RUN_ID")
    if run_id:
        if not RUN_NAME.fullmatch(run_id) or not (root / run_id / "run.json").is_file():
            raise FileNotFoundError(f"No benchmark run named {run_id!r} under {root}")
        run = Run(root / run_id)
    else:
        choices = [
            (int(match[1]), path) for path in root.glob("*")
            if (match := RUN_NAME.fullmatch(path.name)) and (path / "run.json").is_file()
        ]
        if not choices:
            raise FileNotFoundError("Run 00_setup.ipynb to create a benchmark run first.")
        run = Run(max(choices)[1])
    if writable:
        run.require_open()
    return run
