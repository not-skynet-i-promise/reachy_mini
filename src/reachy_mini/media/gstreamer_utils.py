"""Shared GStreamer helpers used by camera and audio backends."""

import logging
import time
from collections.abc import Iterable
from typing import Optional

try:
    import gi
except ImportError as e:
    raise ImportError(
        "The 'gi' module is required but could not be imported. "
        "Please check the gstreamer installation."
    ) from e

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
gi.require_version("GstPbutils", "1.0")

from gi.repository import Gst, GstApp, GstPbutils  # noqa: E402

GSTREAMER_STATE_CHANGE_TIMEOUT_NS = 5 * Gst.SECOND


def set_pipelines_state_and_wait(
    pipelines: Iterable[tuple[str, object]],
    state: Gst.State,
    timeout_ns: int = GSTREAMER_STATE_CHANGE_TIMEOUT_NS,
) -> None:
    """Set several GStreamer pipelines to *state* and verify the transition.

    All state-change requests are issued before waiting, so the timeout is a
    single bound for the whole group rather than one timeout per pipeline.
    This matters during shutdown: camera, microphone, speaker, and per-peer
    playback pipelines must all release their hardware before the daemon may
    report that media is available to another process.

    Args:
        pipelines: ``(diagnostic_name, pipeline)`` pairs. Duplicate pipeline
            objects are coalesced.
        state: Required final GStreamer state.
        timeout_ns: Shared deadline for all transitions, in nanoseconds.

    Raises:
        RuntimeError: If a state-change request fails, raises, times out, or
            settles in a state other than *state*.

    """
    unique: list[tuple[str, object]] = []
    seen: set[int] = set()
    for name, pipeline in pipelines:
        identity = id(pipeline)
        if identity in seen:
            continue
        seen.add(identity)
        unique.append((name, pipeline))

    errors: list[str] = []
    waitable: list[tuple[str, object]] = []
    for name, pipeline in unique:
        try:
            result = pipeline.set_state(state)  # type: ignore[attr-defined]
        except Exception as exc:
            errors.append(f"{name}: state request raised {exc}")
            continue
        if result == Gst.StateChangeReturn.FAILURE:
            errors.append(f"{name}: state request failed")
            continue
        waitable.append((name, pipeline))

    deadline_ns = time.monotonic_ns() + timeout_ns
    for name, pipeline in waitable:
        remaining_ns = max(0, deadline_ns - time.monotonic_ns())
        try:
            result, current, pending = pipeline.get_state(  # type: ignore[attr-defined]
                remaining_ns
            )
        except Exception as exc:
            errors.append(f"{name}: state verification raised {exc}")
            continue
        if result == Gst.StateChangeReturn.FAILURE:
            errors.append(f"{name}: state transition failed")
        elif current != state:
            errors.append(
                f"{name}: state is {current!s} with {pending!s} pending, "
                f"expected {state!s}"
            )

    if errors:
        raise RuntimeError("GStreamer state barrier failed: " + "; ".join(errors))


def handle_default_bus_message(
    logger: logging.Logger,
    msg: Gst.Message,
    pipeline: Gst.Pipeline,
) -> bool:
    """Handle GStreamer bus messages with sensible defaults.

    - ``EOS``: log a warning and return False (the bus watch is
      removed).
    - ``ERROR``: log the parsed error and return False.
    - ``WARNING``: log the parsed warning and keep the watch alive.
    - ``LATENCY``: call ``pipeline.recalculate_latency()`` and return
      True.
    - Anything else: return True (keep the watch alive).

    Callers can wrap this in their own handler to inject extra logic
    for a specific message type, then fall through to this helper for
    the common cases.
    """
    if msg.type == Gst.MessageType.EOS:
        logger.warning("End-of-stream")
        return False
    elif msg.type == Gst.MessageType.ERROR:
        err, debug = msg.parse_error()
        logger.error(f"Error: {err} {debug}")
        return False
    elif msg.type == Gst.MessageType.WARNING:
        err, debug = msg.parse_warning()
        logger.warning(f"Warning: {err} {debug}")
    elif msg.type == Gst.MessageType.LATENCY:
        pipeline.recalculate_latency()
        logger.debug("Recalculate latency")
    return True


def get_sample(
    appsink: GstApp.AppSink,
    logger: logging.Logger,
    timeout_ns: int = 20_000_000,
) -> Optional[bytes]:
    """Pull a sample from a GStreamer AppSink with a bounded timeout.

    Args:
        appsink: The GStreamer AppSink element to pull from.
        logger: Logger for warnings.
        timeout_ns: How long to wait for a sample, in nanoseconds. Defaults to
            20 ms, which suits video-rate pulling where a missed frame is fine.
            One-shot encoders (e.g. ``read_jpeg``) need a larger value so the
            pipeline has time to preroll on a loaded machine.

    Returns:
        Raw bytes of the buffer, or ``None`` if no sample was available.

    """
    sample = appsink.try_pull_sample(timeout_ns)
    if sample is None:
        return None
    data = None
    if isinstance(sample, Gst.Sample):
        buf = sample.get_buffer()
        if buf is None:
            logger.warning("Buffer is None")
        data = buf.extract_dup(0, buf.get_size())
    return data


def is_valid_audio_file(path: str) -> bool:
    """Return whether the file at *path* is a decodable audio file.

    Uses GStreamer's ``pbutils`` discoverer — the same machinery used to play
    sounds — so anything that passes here is guaranteed to be playable. The
    probe inspects the media's structure rather than trusting the extension,
    which rejects mislabelled or non-audio payloads.

    Fails closed: returns ``False`` if the probe errors out for any reason.

    Args:
        path: Filesystem path to the file to validate.

    Returns:
        ``True`` if the file is a decodable media file with at least one audio
        stream, ``False`` otherwise.

    """
    Gst.init([])  # idempotent
    try:
        discoverer = GstPbutils.Discoverer.new(5 * Gst.SECOND)
        info = discoverer.discover_uri(Gst.filename_to_uri(path))
    except Exception as e:
        logging.warning(f"Could not validate audio file {path}: {e}")
        return False

    return (
        info.get_result() == GstPbutils.DiscovererResult.OK
        and len(info.get_audio_streams()) > 0
    )


def audio_duration_seconds(path: str) -> float:
    """Return the media duration in seconds via GStreamer's discoverer.

    Works for any container the daemon can play (WAV, OGG, MP3, FLAC, ...).

    Args:
        path: Filesystem path to the media file.

    Returns:
        The duration in seconds.

    """
    Gst.init([])  # idempotent
    info = GstPbutils.Discoverer.new(5 * Gst.SECOND).discover_uri(
        Gst.filename_to_uri(path)
    )
    return float(info.get_duration()) / 1_000_000_000
