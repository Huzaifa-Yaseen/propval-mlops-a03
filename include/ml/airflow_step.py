"""Run Airflow's model operations with the serving image's Python and ML versions."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from include.ml.paths import ROOT


def run_step(step, *arguments):
    python = os.getenv("PROPVAL_ML_PYTHON")
    if not python:
        return _execute(step, arguments)

    environment = os.environ.copy()
    runtime_lib = str(Path(python).parents[1] / "lib")
    library_paths = [runtime_lib, environment.get("LD_LIBRARY_PATH", "")]
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, library_paths))
    with TemporaryDirectory() as directory:
        result_path = Path(directory) / "result.json"
        result = subprocess.run(
            [python, "-m", "include.ml.airflow_step", step, json.dumps(arguments), str(result_path)],
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        print(result.stdout, end="")
        result.check_returncode()
        return json.loads(result_path.read_text(encoding="utf-8"))


def _execute(step, arguments):
    from include.ml import workflows

    steps = {
        "prepare_training": workflows.prepare_training,
        "train_candidate": workflows.train_candidate,
        "evaluate_candidate": workflows.evaluate_candidate,
        "comparison": workflows.comparison,
        "promote": workflows.promote,
        "scoring_inputs": workflows.scoring_inputs,
        "score_batch": workflows.score_batch,
        "save_predictions": workflows.save_predictions,
        "monitoring_stats": workflows.monitoring_stats,
    }
    return steps[step](*arguments)


if __name__ == "__main__":
    step_name, arguments_json, output_file = sys.argv[1:]
    value = _execute(step_name, json.loads(arguments_json))
    Path(output_file).write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
