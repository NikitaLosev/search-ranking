"""Переносимое логирование экспериментов в локальный MLflow (SQLite) и выгрузка runs.csv."""

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRACKING_DIR = ROOT / 'tracking'
TRACKING_URI = f'sqlite:///{TRACKING_DIR / "mlflow.db"}'
ARTIFACT_DIR = TRACKING_DIR / 'artifacts'
EXPERIMENT = 'search-ranking'
KEY = ['search_id', 'item_id']


def predictions_sha256(predictions: pd.DataFrame) -> str:
    """search_id, item_id, score -> sha256 по точным значениям score, не зависит от порядка строк."""
    ordered = predictions[[*KEY, 'score']].sort_values(KEY)
    digest = hashlib.sha256('\n'.join(ordered['search_id'] + ':' + ordered['item_id']).encode())
    digest.update(ordered['score'].to_numpy(dtype=np.float64).tobytes())
    return digest.hexdigest()


def _sync_artifact_location() -> None:
    """При переносе базы на другую машину обновляет artifact_location на локальный ARTIFACT_DIR."""
    db_path = TRACKING_DIR / 'mlflow.db'
    if not db_path.exists():
        return
    with sqlite3.connect(db_path) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiments'").fetchone():
            conn.execute(
                'UPDATE experiments SET artifact_location = ? WHERE name = ?', (ARTIFACT_DIR.as_uri(), EXPERIMENT)
            )


def start_experiment() -> str:
    """-> id эксперимента; создает базу и папку артефактов при первом вызове."""
    TRACKING_DIR.mkdir(exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    _sync_artifact_location()
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is not None:
        return experiment.experiment_id
    return mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_DIR.as_uri())


def log_run(
    hypothesis: str,
    name: str,
    *,
    params: dict,
    metrics: dict[str, float],
    per_search: dict[str, pd.Series],
    predictions: dict[str, pd.DataFrame],
) -> str:
    """Записывает прогон (параметры, метрики, per-search NDCG и sha256 прогнозов) в MLflow -> run_id."""
    experiment_id = start_experiment()
    with mlflow.start_run(experiment_id=experiment_id, run_name=name) as run:
        mlflow.set_tags({'hypothesis': hypothesis})
        mlflow.log_params(
            {k: json.dumps(v, ensure_ascii=False) if isinstance(v, list | dict) else v for k, v in params.items()}
        )
        mlflow.log_metrics(metrics)
        mlflow.log_params({f'sha256_{split}': predictions_sha256(df) for split, df in predictions.items()})
        with tempfile.TemporaryDirectory() as tmp:
            for split, series in per_search.items():
                path = Path(tmp) / f'ndcg_per_search_{split}.csv'
                series.rename('ndcg').rename_axis('search_id').to_csv(path)
                mlflow.log_artifact(str(path))
        return run.info.run_id


def per_search_from_run(run_id: str, split: str) -> pd.Series:
    """run_id и сплит -> NDCG по выдачам из артефактов прогона."""
    mlflow.set_tracking_uri(TRACKING_URI)
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=f'ndcg_per_search_{split}.csv')
    return pd.read_csv(path, index_col='search_id', dtype={'search_id': 'str'})['ndcg']


def export_runs_csv(output: Path = TRACKING_DIR / 'runs.csv') -> pd.DataFrame:
    """-> таблица всех прогонов эксперимента, сохраненная в CSV."""
    mlflow.set_tracking_uri(TRACKING_URI)
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=['attributes.start_time ASC'])
    runs.to_csv(output, index=False)
    return runs
