"""Hardware-free contracts for the daemon media-server lifecycle barrier."""

from __future__ import annotations

import logging
from threading import Lock
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from gi.repository import Gst

import reachy_mini.media.media_server as media_server_module
from reachy_mini.media.gstreamer_utils import set_pipelines_state_and_wait
from reachy_mini.media.media_server import GstMediaServer


class _Pipeline:
    def __init__(
        self,
        current: Gst.State = Gst.State.NULL,
        *,
        follow_requests: bool = False,
        journal: list[str] | None = None,
        name: str = "pipeline",
    ) -> None:
        self.current = current
        self.follow_requests = follow_requests
        self.journal = journal
        self.name = name
        self.requested: list[Gst.State] = []

    def set_state(self, state: Gst.State) -> Gst.StateChangeReturn:
        self.requested.append(state)
        if self.journal is not None:
            self.journal.append(f"set:{self.name}")
        if self.follow_requests:
            self.current = state
        return Gst.StateChangeReturn.SUCCESS

    def get_state(
        self, _timeout_ns: int
    ) -> tuple[Gst.StateChangeReturn, Gst.State, Gst.State]:
        if self.journal is not None:
            self.journal.append(f"get:{self.name}")
        return Gst.StateChangeReturn.SUCCESS, self.current, Gst.State.VOID_PENDING


class _Thread:
    def __init__(self, stops: bool = True) -> None:
        self.alive = True
        self.stops = stops
        self.joined: list[float] = []

    def is_alive(self) -> bool:
        return self.alive

    def join(self, timeout: float) -> None:
        self.joined.append(timeout)
        if self.stops:
            self.alive = False


def _server() -> GstMediaServer:
    server = cast(GstMediaServer, object.__new__(GstMediaServer))
    server._logger = logging.getLogger("test_media_server_shutdown")
    server._media_lifecycle_lock = Lock()
    server._incoming_audio_lock = Lock()
    server._media_stopping = False
    server._media_started = True
    server._closed = False
    server._sender_ready = True
    server._incoming_audio = {}
    server._pipeline_playback = None
    server._playbin = None
    server._webrtcechoprobe = None
    server._aec_enabled = False
    server._head_wobbler = None
    server._pose_push_source_id = None
    server._loop = MagicMock()
    server._thread_bus_calls = cast(Any, _Thread())
    server._bus_sender = MagicMock()
    return server


def test_pipeline_barrier_requests_every_transition_before_waiting() -> None:
    """Issue all state requests before spending the shared wait budget."""
    journal: list[str] = []
    first = _Pipeline(journal=journal, name="first")
    second = _Pipeline(journal=journal, name="second")

    set_pipelines_state_and_wait([("first", first), ("second", second)], Gst.State.NULL)

    assert journal == ["set:first", "set:second", "get:first", "get:second"]


def test_media_server_stop_covers_and_forgets_only_verified_owners() -> None:
    """Release sender, peer speaker, and sound as one successful barrier."""
    server = _server()
    sender, speaker, sound = _Pipeline(), _Pipeline(), _Pipeline()
    pad = MagicMock()
    peer_bus = MagicMock()
    server._pipeline_sender = cast(Any, sender)
    server._pipeline_playback = cast(Any, speaker)
    server._playbin = cast(Any, sound)
    server._incoming_audio = {
        "peer": {
            "playback_pipeline": speaker,
            "pad": pad,
            "probe_id": 42,
            "bus": peer_bus,
        }
    }

    server.stop()

    assert sender.requested == speaker.requested == sound.requested == [Gst.State.NULL]
    pad.remove_probe.assert_called_once_with(42)
    peer_bus.remove_watch.assert_called_once_with()
    assert server._incoming_audio == {}
    assert server._pipeline_sender is None
    assert server._pipeline_playback is server._playbin is None
    assert server._media_stopping is True
    assert server._media_started is False


def test_media_server_retains_failed_peer_and_rejects_late_setup() -> None:
    """Keep a failed speaker reachable and refuse a callback behind stop."""
    server = _server()
    stuck = _Pipeline(Gst.State.PLAYING)
    server._pipeline_sender = cast(Any, _Pipeline())
    server._pipeline_playback = cast(Any, stuck)
    server._incoming_audio = {
        "peer": {
            "playback_pipeline": stuck,
            "pad": None,
            "probe_id": None,
            "bus": MagicMock(),
        }
    }

    with pytest.raises(RuntimeError, match="incoming audio peer"):
        server.stop()
    assert server._incoming_audio["peer"]["playback_pipeline"] is stuck
    assert server._pipeline_playback is stuck

    server._setup_incoming_audio = MagicMock()  # type: ignore[method-assign]
    server._on_consumer_pad_added(MagicMock(), MagicMock(), "late")
    server._setup_incoming_audio.assert_not_called()


def _audio_pad() -> MagicMock:
    pad = MagicMock()
    pad.get_direction.return_value = Gst.PadDirection.SRC
    pad.get_name.return_value = "audio_src"
    structure = MagicMock()
    structure.has_field.return_value = True
    structure.get_string.return_value = "audio"
    caps = MagicMock()
    caps.get_size.return_value = 1
    caps.get_structure.return_value = structure
    pad.get_current_caps.return_value = caps
    return pad


def test_peer_setup_exception_cleans_its_early_registered_pipeline() -> None:
    """Do not orphan the pipeline created before sender lookup fails."""
    server = _server()
    server._pipeline_sender = None

    with pytest.raises(RuntimeError, match="sender is not available"):
        server._on_consumer_pad_added(MagicMock(), _audio_pad(), "peer")

    assert server._incoming_audio == {}
    assert server._pipeline_playback is None


def test_peer_setup_retains_pipeline_when_exception_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the early registry entry when its NULL transition cannot verify."""
    server = _server()
    server._pipeline_sender = None

    def fail_barrier(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("pipeline remains live")

    monkeypatch.setattr(
        media_server_module, "set_pipelines_state_and_wait", fail_barrier
    )

    with pytest.raises(RuntimeError, match="cleanup was incomplete"):
        server._on_consumer_pad_added(MagicMock(), _audio_pad(), "peer")

    assert server._incoming_audio["peer"]["playback_pipeline"] is not None
    assert (
        server._pipeline_playback is server._incoming_audio["peer"]["playback_pipeline"]
    )


def test_failed_start_stays_stopped_and_forgets_only_cleaned_sender() -> None:
    """Do not unlatch media setup or publish acquisition after a failed start."""
    server = _server()
    sender = _Pipeline(Gst.State.NULL)
    server._pipeline_sender = cast(Any, sender)
    server._media_started = False
    server._media_stopping = True

    with pytest.raises(RuntimeError, match="expected.*PLAYING"):
        server.start()

    assert sender.requested == [Gst.State.PLAYING, Gst.State.NULL]
    assert server._pipeline_sender is None
    assert server._media_started is False
    assert server._media_stopping is True


def test_reacquire_rebuilds_after_removing_the_previous_bus_watch() -> None:
    """Use the initial sender once, then one fresh watch per release cycle."""
    server = _server()
    first = _Pipeline(follow_requests=True)
    first_bus = server._bus_sender
    server._pipeline_sender = cast(Any, first)
    server._media_started = False
    server._media_stopping = True

    server.start()
    server.stop()

    second = _Pipeline(follow_requests=True)
    second_bus = MagicMock()

    def rebuild() -> None:
        server._pipeline_sender = cast(Any, second)
        server._bus_sender = second_bus
        server._sender_ready = True

    server._build_pipeline = rebuild  # type: ignore[method-assign]
    server.start()

    first_bus.remove_watch.assert_called_once_with()
    assert first.requested == [Gst.State.PLAYING, Gst.State.NULL]
    assert second.requested == [Gst.State.PLAYING]
    assert server._pipeline_sender is second
    assert server._media_started is True


def test_close_joins_loop_only_after_the_media_barrier_passes() -> None:
    """A successful close has no live sender watch or GLib loop."""
    server = _server()
    sender = _Pipeline()
    thread = cast(_Thread, server._thread_bus_calls)
    bus = server._bus_sender
    server._pipeline_sender = cast(Any, sender)

    server.close()

    assert sender.requested == [Gst.State.NULL]
    bus.remove_watch.assert_called_once_with()
    server._loop.quit.assert_called_once_with()
    assert thread.joined == [5.0]
    assert server._closed is True


def test_close_failure_keeps_loop_watch_and_sender_for_retry() -> None:
    """Do not dismantle supervision while a media owner remains live."""
    server = _server()
    stuck = _Pipeline(Gst.State.PLAYING)
    bus = server._bus_sender
    server._pipeline_sender = cast(Any, stuck)

    with pytest.raises(RuntimeError, match="media sender"):
        server.close()

    assert server._pipeline_sender is stuck
    bus.remove_watch.assert_not_called()
    server._loop.quit.assert_not_called()
    assert server._thread_bus_calls.is_alive()
    assert server._closed is False
