"""Regression tests for wrapper-script launchd backend detection.

A ``KeepAlive`` LaunchAgent may run a shell wrapper that loads secrets and then
``exec``s ``hermes serve``. Its ``ProgramArguments`` names no hermes command, but
``launchctl print`` reports the live PID of the backend, so the job must still be
included in the loaded-backend inventory (it used to be skipped, and the update
then misclassified the launchd-supervised backend as ``manual-serve``).
"""
import os
import shlex
from unittest import mock

import pytest

from hermes_cli import main_dashboard

# ``_loaded_launchd_backend_jobs`` reads ``sys.platform`` directly (no host seam), so
# the scan runs only on a real macOS host — never by faking the platform.
pytestmark = pytest.mark.platforms("macos")


WRAPPER_PLIST = (
    '<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0">\n<dict>\n'
    "  <key>Label</key>\n  <string>com.example.hermes-wrapper</string>\n"
    "  <key>ProgramArguments</key>\n  <array>\n"
    "    <string>/bin/sh</string>\n    <string>/tmp/start-hermes-serve.sh</string>\n"
    "  </array>\n</dict>\n</plist>\n"
)

PLAIN_PLIST = (
    '<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0">\n<dict>\n'
    "  <key>Label</key>\n  <string>ai.hermes.dashboard.test</string>\n"
    "  <key>ProgramArguments</key>\n  <array>\n"
    "    <string>/usr/local/bin/hermes</string>\n    <string>serve</string>\n"
    "    <string>--port</string>\n    <string>9119</string>\n"
    "  </array>\n</dict>\n</plist>\n"
)

LIVE_BACKEND_ARGV = [
    "/Users/me/.hermes/hermes-agent/venv/bin/python",
    "-m", "hermes_cli.main", "serve", "--port", "9119",
]

# The published ``hermes`` launcher: ``ps`` prints its multi-line ``-c`` source as loose words.
LIVE_LAUNCHER_ARGV = [
    "/Users/me/.hermes/tools/python/bin/python3", "-I", "-c",
    "import os, re, sys\nfrom hermes_cli.main import main\nsys.exit(main())",
    "serve", "--port", "9119",
]


@pytest.mark.parametrize("live_argv", [LIVE_BACKEND_ARGV, LIVE_LAUNCHER_ARGV], ids=["module", "launcher"])
def test_wrapper_job_is_included_when_its_live_process_is_a_backend(tmp_path, live_argv):
    ps_words = shlex.split(" ".join(live_argv).replace("\n", "\\012"))
    (tmp_path / "com.example.hermes-wrapper.plist").write_text(WRAPPER_PLIST, encoding="utf-8")
    with mock.patch(
        "hermes_cli.gateway._launchd_print_service_pid", return_value=(True, 4321)
    ), mock.patch(
        "hermes_cli.main_dashboard._pid_argv", return_value=live_argv
    ) as exact_argv, mock.patch(
        "hermes_cli.main_dashboard._dashboard_cmdline_for_pid", return_value=ps_words
    ):
        jobs = main_dashboard._loaded_launchd_backend_jobs([("agent", tmp_path)])
    assert jobs == [
        (f"gui/{os.getuid()}", "com.example.hermes-wrapper", live_argv, 4321)
    ]
    exact_argv.assert_called_once_with(4321)


def test_wrapper_job_is_skipped_when_its_live_process_is_not_a_backend(tmp_path):
    (tmp_path / "com.example.hermes-wrapper.plist").write_text(WRAPPER_PLIST, encoding="utf-8")
    with mock.patch(
        "hermes_cli.gateway._launchd_print_service_pid", return_value=(True, 4321)
    ), mock.patch(
        "hermes_cli.main_dashboard._pid_argv", return_value=["/bin/zsh"]
    ):
        assert main_dashboard._loaded_launchd_backend_jobs([("agent", tmp_path)]) == []


def test_unloaded_wrapper_job_never_reads_a_process(tmp_path):
    (tmp_path / "com.example.hermes-wrapper.plist").write_text(WRAPPER_PLIST, encoding="utf-8")
    with mock.patch(
        "hermes_cli.gateway._launchd_print_service_pid", return_value=(False, None)
    ), mock.patch(
        "hermes_cli.main_dashboard._pid_argv"
    ) as exact_argv:
        assert main_dashboard._loaded_launchd_backend_jobs([("agent", tmp_path)]) == []
    exact_argv.assert_not_called()


def test_plain_backend_plist_never_reads_a_process(tmp_path):
    (tmp_path / "ai.hermes.dashboard.test.plist").write_text(PLAIN_PLIST, encoding="utf-8")
    with mock.patch(
        "hermes_cli.gateway._launchd_print_service_pid", return_value=(True, 4321)
    ), mock.patch(
        "hermes_cli.main_dashboard._pid_argv"
    ) as exact_argv:
        jobs = main_dashboard._loaded_launchd_backend_jobs([("agent", tmp_path)])
    assert jobs == [
        (
            f"gui/{os.getuid()}",
            "ai.hermes.dashboard.test",
            ["/usr/local/bin/hermes", "serve", "--port", "9119"],
            4321,
        )
    ]
    exact_argv.assert_not_called()
