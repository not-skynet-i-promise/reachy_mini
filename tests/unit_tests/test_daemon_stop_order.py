"""Hardware-free contracts for safe daemon shutdown ordering."""

from __future__ import annotations

import asyncio
import logging
from threading import Event
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock

from reachy_mini.daemon.daemon import Daemon
from reachy_mini.io.protocol import DaemonState, MotorControlMode


def _daemon() -> tuple[Daemon, MagicMock, list[str]]:
    journal: list[str] = []
    backend = MagicMock()
    backend.is_shutting_down = False
    backend.should_stop = Event()
    backend.ready = MagicMock()
    backend.goto_sleep = AsyncMock(side_effect=lambda: journal.append("sleep"))
    backend.set_motor_control_mode.side_effect = lambda mode: journal.append(
        f"motor:{mode.value}"
    )
    backend.close.side_effect = lambda: journal.append("backend-close")
    backend.get_status.return_value = SimpleNamespace(error=None)

    daemon = cast(Daemon, object.__new__(Daemon))
    daemon.logger = logging.getLogger("test_daemon_stop_order")
    daemon._status = SimpleNamespace(state=DaemonState.RUNNING, error=None)
    daemon.backend = backend
    daemon.backend_run_thread = None
    daemon.ws_server = None
    daemon._jsonrpc_relay = None
    daemon._media_released = False
    daemon._media_server = MagicMock()
    daemon._media_server.stop.side_effect = lambda: journal.append("media-stop")
    daemon._stop_central_signaling_relay = AsyncMock(
        side_effect=lambda: journal.append("relay-stop")
    )
    daemon._thread_event_publish_status = Event()
    daemon.robot_app_lock = MagicMock()
    return daemon, backend, journal


def test_shutdown_rests_before_releasing_media() -> None:
    """Rest and disable motors before releasing media or the backend."""
    daemon, backend, journal = _daemon()

    state = asyncio.run(daemon.stop(goto_sleep_on_stop=True))

    assert state is DaemonState.STOPPED
    assert journal == [
        f"motor:{MotorControlMode.Enabled.value}",
        "sleep",
        f"motor:{MotorControlMode.Disabled.value}",
        "media-stop",
        "relay-stop",
        "backend-close",
    ]
    assert backend.should_stop.is_set()


def test_sleep_failure_blocks_destructive_teardown() -> None:
    """Keep media, backend, and motors owned after an unproven safe rest."""
    daemon, backend, journal = _daemon()
    backend.goto_sleep.side_effect = RuntimeError("pose unavailable")

    state = asyncio.run(daemon.stop(goto_sleep_on_stop=True))

    assert state is DaemonState.ERROR
    assert journal == [f"motor:{MotorControlMode.Enabled.value}"]
    daemon._media_server.stop.assert_not_called()
    daemon._stop_central_signaling_relay.assert_not_awaited()
    backend.close.assert_not_called()
    assert not backend.should_stop.is_set()
    assert daemon.backend is backend


def test_motor_disable_failure_blocks_destructive_teardown() -> None:
    """Do not release owners when the final motor-disable command fails."""
    daemon, backend, journal = _daemon()

    def set_mode(mode: MotorControlMode) -> None:
        journal.append(f"motor:{mode.value}")
        if mode is MotorControlMode.Disabled:
            raise RuntimeError("motor state unavailable")

    backend.set_motor_control_mode.side_effect = set_mode

    state = asyncio.run(daemon.stop(goto_sleep_on_stop=True))

    assert state is DaemonState.ERROR
    assert journal == [
        f"motor:{MotorControlMode.Enabled.value}",
        "sleep",
        f"motor:{MotorControlMode.Disabled.value}",
    ]
    daemon._media_server.stop.assert_not_called()
    daemon._stop_central_signaling_relay.assert_not_awaited()
    backend.close.assert_not_called()
    assert not backend.should_stop.is_set()
    assert daemon.backend is backend
