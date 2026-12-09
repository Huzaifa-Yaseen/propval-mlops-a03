"""Independent six-hour batch scoring workflow."""

from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, get_current_context, task

from include.ml import workflows as ml


@dag(
    schedule="0 */6 * * *", start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False, max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=15)},
    tags=["propval", "inference"],
)
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model():
        return ml.scoring_inputs()

    @task
    def run_batch_inference(csv):
        run_id = get_current_context()["run_id"]
        return ml.score_batch(csv, ml.run_directory("scoring", run_id) / "scored.csv")

    @task
    def save_batch_predictions(path):
        return ml.save_predictions(path, get_current_context()["run_id"])

    @task
    def compute_monitoring_stats(path):
        return ml.monitoring_stats(path)

    predictions = run_batch_inference(check_inputs_and_model())
    save_batch_predictions(predictions)
    compute_monitoring_stats(predictions)


batch_scoring_pipeline()
