"""История Decision в benchmark.db. Тяжёлые отчёты читаются по запросу."""

import json

from storage.db import session


def save(report):
    summary = {key: report[key] for key in (
        "started_at", "backend", "model", "quantization", "dataset", "startup_s", "warmup",
    )}
    summary["runs"] = [
        {key: value for key, value in level.items() if key not in ("items", "confusion")}
        for level in report["runs"]
    ]
    with session() as conn:
        conn.execute(
            "INSERT INTO decision_runs (run_id, summary_json, report_json) VALUES (?, ?, ?) "
            "ON CONFLICT(run_id) DO NOTHING",
            (report["run_id"], json.dumps(summary, ensure_ascii=False), json.dumps(report, ensure_ascii=False)),
        )


def list_summaries():
    with session() as conn:
        rows = conn.execute("SELECT id, summary_json FROM decision_runs ORDER BY id DESC")
        return [(row["id"], json.loads(row["summary_json"])) for row in rows]


def read(run_pk):
    with session() as conn:
        row = conn.execute("SELECT report_json FROM decision_runs WHERE id = ?", (run_pk,)).fetchone()
        return json.loads(row["report_json"]) if row is not None else None


def comparison_data(run_pks):
    """Загружает метрики без ответов по репликам и извлекает SHA датасета."""
    results = {}
    with session() as conn:
        for run_pk in run_pks:
            row = conn.execute(
                "SELECT summary_json, json_extract(report_json, '$.dataset_sha256') AS dataset_hash "
                "FROM decision_runs WHERE id = ?", (run_pk,),
            ).fetchone()
            if row is not None:
                results[run_pk] = json.loads(row["summary_json"]), row["dataset_hash"]
    return results


def delete(run_pk):
    with session() as conn:
        return conn.execute("DELETE FROM decision_runs WHERE id = ?", (run_pk,)).rowcount > 0
