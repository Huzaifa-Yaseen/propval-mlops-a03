"""Daily challenger retraining and champion promotion."""

from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, get_current_context, task
try:
    from airflow.sdk import TriggerRule
except ImportError:
    from airflow.task.trigger_rule import TriggerRule

from include.ml.airflow_step import run_step
from include.ml.paths import run_directory


@dag(
    schedule="@daily", start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False, max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=15)},
    tags=["propval", "training"],
)
def retrain_and_promote_pipeline():
    @task
    def ingest_and_validate():
        run_id = get_current_context()["run_id"]
        return run_step("prepare_training", str(run_directory("training", run_id) / "training.csv"))

    @task
    def train_random_forest(data_path):
        return run_step("train_candidate", data_path, "random_forest")

    @task
    def train_hist_gb(data_path):
        return run_step("train_candidate", data_path, "hist_gb")

    @task
    def evaluate(model_path, family):
        return run_step("evaluate_candidate", model_path, family)

    @task.branch
    def select_champion(forest, hist):
        _, _, qualifies = run_step("comparison", (forest, hist))
        return "promote_challenger" if qualifies else "keep_current_champion"

    @task
    def promote_challenger(forest, hist):
        return run_step("promote", (forest, hist))

    @task
    def keep_current_champion(forest, hist):
        _, current, _ = run_step("comparison", (forest, hist))
        print("Promotion skipped: the challenger must reach R² >= 0.78 and delta >= 0.005.")
        return current["model_version"]

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary():
        context = get_current_context()
        ti = context["ti"]
        promoted = ti.xcom_pull(task_ids="promote_challenger")
        kept = ti.xcom_pull(task_ids="keep_current_champion")
        print(f"Run {context['run_id']} finished; champion version {promoted or kept}.")

    prepared = ingest_and_validate()
    forest = evaluate.override(task_id="evaluate_random_forest")(
        train_random_forest(prepared), "RandomForestRegressor",
    )
    hist = evaluate.override(task_id="evaluate_hist_gb")(
        train_hist_gb(prepared), "HistGradientBoostingRegressor",
    )
    branch = select_champion(forest, hist)
    decisions = [promote_challenger(forest, hist), keep_current_champion(forest, hist)]
    summary = log_pipeline_summary()
    for decision in decisions:
        branch >> decision >> summary


retrain_and_promote_pipeline()
