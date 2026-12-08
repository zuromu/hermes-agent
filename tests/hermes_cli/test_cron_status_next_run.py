"""Cron status orders persisted next runs by instant, including a DST fold."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from cron import jobs as job_store
from hermes_cli.cron import _next_run_row, _print_active_jobs_summary

# An hour before the frozen clock: past the 15m overdue grace on its own.
_STALE_STAMP = "2026-10-31T03:00:00+00:00"


def _stale_job(**overrides):
    job = {"id": "job-1", "name": "long run", "next_run_at": _STALE_STAMP,
           "enabled": True, "state": "scheduled"}
    job.update(overrides)
    return job


@pytest.fixture(autouse=True)
def _frozen_clock(monkeypatch):
    # Freeze both the scheduler's clock (normalisation) and the CLI's (overdue check): the
    # fixtures below are 2026-11 instants and must never start reading as overdue.
    now = datetime(2026, 10, 31, tzinfo=ZoneInfo("America/New_York"))
    monkeypatch.setattr(job_store, "_hermes_now", lambda: now)
    monkeypatch.setattr("hermes_time.now", lambda: now)


@pytest.mark.parametrize("later,earlier", [
    ("2026-11-01T01:15:00-05:00", "2026-11-01T01:45:00-04:00"),
    ("2026-11-02T09:00:00-05:00", "2026-11-02T08:00:00-05:00"),
    ("2026-11-02T08:00:00-05:00", "2026-11-02T12:30:00+00:00"),
])
def test_status_earliest_persisted_instant(later, earlier, capsys):
    # Only the clock is frozen: creation, persistence, normalization and listing are real.
    late_job = job_store.create_job(prompt="later", schedule=later)
    early_job = job_store.create_job(prompt="earlier", schedule=earlier)
    jobs = job_store.list_jobs()
    assert {job["id"] for job in jobs} == {late_job["id"], early_job["id"]}
    expected = next(job["next_run_at"] for job in jobs if job["id"] == early_job["id"])

    _print_active_jobs_summary(jobs)

    out = capsys.readouterr().out
    assert "2 active job(s)" in out
    assert f"Next run: {expected}\n" in out
    assert job_store.list_jobs() == jobs  # Rendering never reschedules a job.


@pytest.mark.parametrize("jobs,expected", [
    ([], "  No active jobs\n"),
    ([{}, {"next_run_at": None}, {"next_run_at": ""}], "  3 active job(s)\n"),
    ([{"next_run_at": "bad"}, {"next_run_at": 123}], "  2 active job(s)\n"),
    ([{"next_run_at": "bad"}, {"next_run_at": "2026-11-01T06:15:00Z"}],
     "  2 active job(s)\n  Next run: 2026-11-01T06:15:00Z\n"),
    ([{"next_run_at": "2026-11-01T06:15:00Z"},
      {"next_run_at": "2026-11-01T01:15:00-05:00"}],
     "  2 active job(s)\n  Next run: 2026-11-01T06:15:00Z\n"),
])
def test_status_missing_invalid_and_equivalent_instants(jobs, expected, capsys):
    _print_active_jobs_summary(jobs)
    assert capsys.readouterr().out == expected


def test_a_live_run_is_shown_as_running_not_overdue():
    row = _next_run_row(_stale_job(live_execution={"id": "exec-1", "status": "running"}))
    assert row[0] == "Running"
    assert "Overdue" not in row[1]


def test_a_stale_job_without_a_live_run_still_reads_overdue():
    assert _next_run_row(_stale_job())[0] == "Overdue"


def test_status_summary_does_not_call_a_live_run_overdue(capsys):
    _print_active_jobs_summary([_stale_job(live_execution={"id": "exec-1", "status": "running"})])
    out = capsys.readouterr().out
    assert "OVERDUE" not in out
    assert "1 active job(s)" in out


def test_status_count_excludes_a_live_run(monkeypatch, capsys):
    import hermes_cli.cron as cron_cli

    monkeypatch.setattr(cron_cli, "_probe_then_list_jobs",
                        lambda include_disabled: ({}, [_stale_job(live_execution={"id": "exec-1"})]))
    monkeypatch.setattr(cron_cli, "_active_cron_provider_name", lambda: "builtin")
    monkeypatch.setattr(cron_cli, "_print_ticker_health", lambda *args, **kwargs: None)
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda: [123])
    monkeypatch.setattr("hermes_cli.profiles.get_active_profile_name", lambda: "default")
    monkeypatch.setattr("gateway.host_topology.host_gateway_serving", lambda active: None)

    cron_cli.cron_status()

    assert "0 due run(s) not fired" in capsys.readouterr().out
