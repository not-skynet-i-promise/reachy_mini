"""Hardware-free contracts for authoritative media shutdown."""

from __future__ import annotations

import asyncio
import logging
from threading import Lock
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from gi.repository import Gst

from reachy_mini.daemon.daemon import Daemon
from reachy_mini.media.central_signaling_relay import CentralSignalingRelay, RelayState
from reachy_mini.media.gstreamer_utils import set_pipelines_state_and_wait
from reachy_mini.media.media_server import GstMediaServer
from reachy_mini.media.webrtc_client_gstreamer import GstWebRTCClient
from reachy_mini.reachy_mini import ReachyMini


class _Pipeline:
    def __init__(
        self,
        current: Gst.State = Gst.State.NULL,
        *,
        journal: list[str] | None = None,
        name: str = "pipeline",
    ) -> None:
        self.current = current
        self.journal = journal
        self.name = name
        self.requested: list[Gst.State] = []

    def set_state(self, state: Gst.State) -> Gst.StateChangeReturn:
        self.requested.append(state)
        if self.journal is not None:
            self.journal.append(f"set:{self.name}")
        return Gst.StateChangeReturn.SUCCESS

    def get_state(
        self, _timeout_ns: int
    ) -> tuple[Gst.StateChangeReturn, Gst.State, Gst.State]:
        if self.journal is not None:
            self.journal.append(f"get:{self.name}")
        return Gst.StateChangeReturn.SUCCESS, self.current, Gst.State.VOID_PENDING


class _Thread:
    def __init__(self, stops: bool) -> None:
        self.alive = True
        self.stops = stops
        self.joined: list[float] = []

    def is_alive(self) -> bool:
        return self.alive

    def join(self, timeout: float) -> None:
        self.joined.append(timeout)
        if self.stops:
            self.alive = False


def test_pipeline_barrier_starts_every_transition_before_waiting() -> None:
    journal: list[str] = []
    first = _Pipeline(journal=journal, name="first")
    second = _Pipeline(journal=journal, name="second")

    set_pipelines_state_and_wait([("first", first), ("second", second)], Gst.State.NULL)

    assert journal == ["set:first", "set:second", "get:first", "get:second"]


def _server() -> GstMediaServer:
    server = cast(GstMediaServer, object.__new__(GstMediaServer))
    server._logger = logging.getLogger("test_media_shutdown")
    server._media_lifecycle_lock = Lock()
    server._incoming_audio_lock = Lock()
    server._media_stopping = False
    server._incoming_audio = {}
    server._pipeline_playback = None
    server._playbin = None
    server._webrtcechoprobe = None
    server._head_wobbler = None
    server._loop = MagicMock()
    server._bus_sender = MagicMock()
    return server


def test_media_server_stop_covers_all_hardware_pipelines() -> None:
    server = _server()
    sender, speaker, sound = _Pipeline(), _Pipeline(), _Pipeline()
    pad = MagicMock()
    server._pipeline_sender = cast(Any, sender)
    server._pipeline_playback = cast(Any, speaker)
    server._playbin = cast(Any, sound)
    server._incoming_audio = {
        "peer": {"playback_pipeline": speaker, "pad": pad, "probe_id": 42}
    }

    server.stop()

    assert sender.requested == speaker.requested == sound.requested == [Gst.State.NULL]
    pad.remove_probe.assert_called_once_with(42)
    assert server._incoming_audio == {}
    assert server._pipeline_playback is server._playbin is None
    assert server._media_stopping is True


def test_media_server_retains_failed_peer_and_rejects_late_setup() -> None:
    server = _server()
    stuck = _Pipeline(Gst.State.PLAYING)
    server._pipeline_sender = cast(Any, _Pipeline())
    server._pipeline_playback = cast(Any, stuck)
    server._incoming_audio = {
        "peer": {"playback_pipeline": stuck, "pad": None, "probe_id": None}
    }

    with pytest.raises(RuntimeError, match="incoming audio peer"):
        server.stop()
    assert server._incoming_audio["peer"]["playback_pipeline"] is stuck

    server._setup_incoming_audio = MagicMock()  # type: ignore[method-assign]
    server._on_consumer_pad_added(MagicMock(), MagicMock(), "late")
    server._setup_incoming_audio.assert_not_called()


@pytest.mark.parametrize(
    ("pipeline_state", "thread_stops", "error"),
    [
        (Gst.State.NULL, True, None),
        (Gst.State.PLAYING, True, "expected.*NULL"),
        (Gst.State.NULL, False, "GLib loop did not stop"),
    ],
)
def test_webrtc_client_close_requires_pipeline_and_loop_barriers(
    pipeline_state: Gst.State, thread_stops: bool, error: str | None
) -> None:
    client = cast(GstWebRTCClient, object.__new__(GstWebRTCClient))
    client._pipeline_record = cast(Any, _Pipeline(pipeline_state))
    jpeg_pipeline = _Pipeline()
    client._jpeg_pipeline = cast(Any, jpeg_pipeline)
    client._loop = MagicMock()
    thread = _Thread(thread_stops)
    client._thread_bus_calls = cast(Any, thread)

    if error is None:
        client.close()
    else:
        with pytest.raises(RuntimeError, match=error):
            client.close()

    assert client._pipeline_record.requested == [Gst.State.NULL]
    assert jpeg_pipeline.requested == [Gst.State.NULL]
    assert thread.joined == [5.0]
    thread.alive = False


@pytest.mark.parametrize("thread_stops", [True, False])
def test_relay_stop_publishes_only_joined_state(thread_stops: bool) -> None:
    robot_lock = MagicMock()
    relay = CentralSignalingRelay(robot_app_lock=robot_lock)
    thread = _Thread(thread_stops)
    relay._thread = cast(Any, thread)
    relay._running = True
    relay._state = RelayState.CONNECTED

    if thread_stops:
        asyncio.run(relay.stop())
        assert relay._thread is None
        assert relay.state is RelayState.STOPPED
        robot_lock.release_remote.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="Relay thread did not stop"):
            asyncio.run(relay.stop())
        assert relay._thread is thread
        assert relay.state is RelayState.ERROR
        robot_lock.release_remote.assert_not_called()
        thread.alive = False


@pytest.mark.parametrize("failed_owner", [None, "media", "relay"])
def test_daemon_release_flags_require_both_barriers(failed_owner: str | None) -> None:
    daemon = cast(Daemon, object.__new__(Daemon))
    daemon.logger = logging.getLogger("test_daemon_media_release")
    daemon._media_server = MagicMock()
    daemon._media_released = False
    daemon._status = SimpleNamespace(media_released=False)
    daemon._stop_central_signaling_relay = AsyncMock()  # type: ignore[method-assign]
    if failed_owner == "media":
        daemon._media_server.stop.side_effect = RuntimeError("speaker live")
    elif failed_owner == "relay":
        daemon._stop_central_signaling_relay.side_effect = RuntimeError("relay live")

    if failed_owner is None:
        asyncio.run(daemon.release_media())
    else:
        with pytest.raises(RuntimeError, match="ownership was not released"):
            asyncio.run(daemon.release_media())

    daemon._stop_central_signaling_relay.assert_awaited_once()
    assert daemon._media_released is (failed_owner is None)
    assert daemon._status.media_released is (failed_owner is None)
    daemon._media_server = None


def test_sdk_release_requires_daemon_confirmation() -> None:
    mini = cast(ReachyMini, object.__new__(ReachyMini))
    mini.client = MagicMock()
    mini.client.release_media.return_value = False
    mini.media_manager = MagicMock()
    mini._media_released = False
    mini.logger = logging.getLogger("test_sdk_media_release")

    with pytest.raises(RuntimeError, match="did not confirm media release"):
        mini.release_media()

    assert mini._media_released is False
    mini.media_manager.close.assert_not_called()
