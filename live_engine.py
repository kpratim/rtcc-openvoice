"""
live_engine.py — live microphone voice conversion
-------------------------------------------------
microphone → StreamingConverter → output device (normally a virtual cable
such as BlackHole, which Zoom / Meet then use as their microphone).

  StreamingConverter : fixed-size blocks in, same-size converted blocks out
  LiveSession        : audio devices, resampling, buffering, worker thread

If conversion falls behind, listeners hear silence. The unconverted
microphone signal is never sent to the output.

Live output does NOT carry the OpenVoice watermark that file conversion adds:
the watermark needs one-second segments, which are longer than a live block.
"""

import os
import tempfile
import threading
import time
from collections import deque

import numpy as np
import soundfile as sf
import soxr
import torch

MODEL_SR = 22050
HOP = 256                 # model frame size; windows stay aligned to it

CONTEXT_MS = 250          # past audio the model sees but which is not re-emitted
LOOKAHEAD_MS = 80         # future audio the model needs at the right edge
CROSSFADE_MS = 40
DEFAULT_BLOCK_MS = 400    # smallest block that passes benchmark_live.py on M1/MPS
MIN_BLOCK_MS = 100

SILENCE_DBFS = -55.0
JITTER_MS = 60            # safety margin held in the output buffer
MAX_EXTRA_MS = 250        # output backlog allowed beyond one block

VIRTUAL_CABLES = ("blackhole", "cable input", "vb-cable", "vb-audio")
NO_CABLE_HELP = (
    "No virtual microphone found.\n"
    "  Install one:  brew install blackhole-2ch   (reboot if it does not appear)\n"
    "  Or pick an output with --output_device (see --list_devices)."
)


def _frames(ms: float) -> int:
    return max(1, round(ms / 1000 * MODEL_SR / HOP))


# ── Model ────────────────────────────────────────────────────────────────────

def get_live_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_live_converter(openvoice_dir: str = "./OpenVoice", device: str | None = None,
                        config_path: str | None = None, ckpt_path: str | None = None):
    """Load only the tone converter; live mode does not need the TTS model."""
    from openvoice_loader import ensure_openvoice_on_path, load_tone_converter

    ensure_openvoice_on_path(openvoice_dir)
    base = os.path.join(openvoice_dir, "openvoice", "checkpoints", "converter")
    converter = load_tone_converter(
        config_path or os.path.join(base, "config.json"),
        ckpt_path or os.path.join(base, "checkpoint.pth"),
        device or get_live_device(),
    )
    converter.watermark_model = None  # unused here; frees memory
    _remove_weight_norm(converter.model)
    return converter


def _remove_weight_norm(model) -> None:
    """Fold weight normalisation into the weights: same output, faster inference."""
    from torch.nn.utils import remove_weight_norm

    for module in model.modules():
        try:
            remove_weight_norm(module)
        except ValueError:  # this layer has none
            pass


def infer_window(converter, audio: np.ndarray, src_se, tgt_se) -> np.ndarray:
    """Convert one in-memory window of 22,050 Hz mono float32 audio."""
    from openvoice.mel_processing import spectrogram_torch

    d = converter.hps.data
    with torch.inference_mode():
        y = torch.from_numpy(audio).to(converter.device).unsqueeze(0)
        spec = spectrogram_torch(y, d.filter_length, d.sampling_rate,
                                 d.hop_length, d.win_length, center=False)
        lengths = torch.tensor([spec.size(-1)], device=spec.device)
        # tau=0 removes sampling noise, so overlapping windows agree.
        out = converter.model.voice_conversion(
            spec, lengths, sid_src=src_se, sid_tgt=tgt_se, tau=0.0)[0][0, 0]
        return out.float().cpu().numpy()


# ── Streaming conversion ─────────────────────────────────────────────────────

class StreamingConverter:
    """
    Converts consecutive blocks of `block_size` samples.

    `infer` maps a window to an equally long converted window. Output is the
    converted input delayed by `delay_samples`.
    """

    def __init__(self, infer, block_ms: float = DEFAULT_BLOCK_MS,
                 context_ms: float = CONTEXT_MS, silence_dbfs: float = SILENCE_DBFS):
        if block_ms < MIN_BLOCK_MS:
            raise ValueError(f"Block size must be at least {MIN_BLOCK_MS} ms.")
        self._infer = infer
        self.block_size = _frames(block_ms) * HOP
        self._context = _frames(context_ms) * HOP
        self._xfade = _frames(CROSSFADE_MS) * HOP
        self.delay_samples = self._xfade + _frames(LOOKAHEAD_MS) * HOP
        self._threshold = 10 ** (silence_dbfs / 20)
        self._window = np.zeros(
            self._context + self.block_size + self.delay_samples, np.float32)
        self._tail = np.zeros(self._xfade, np.float32)
        self._fade_in = np.linspace(0, 1, self._xfade, endpoint=False, dtype=np.float32)

    @property
    def window_size(self) -> int:
        return len(self._window)

    def warmup(self) -> None:
        for _ in range(3):
            self._infer(np.zeros_like(self._window))

    def _is_silent(self) -> bool:
        active = self._window[self._context:]
        n = len(active) // HOP
        rms = np.sqrt(np.mean(active[: n * HOP].reshape(n, HOP) ** 2, axis=1))
        return bool(rms.max() < self._threshold)

    def process(self, block: np.ndarray) -> np.ndarray:
        if len(block) != self.block_size:
            raise ValueError(f"Expected {self.block_size} samples, got {len(block)}")
        self._window = np.concatenate([self._window[self.block_size:], block])

        if self._is_silent():
            converted = np.zeros_like(self._window)
        else:
            converted = self._infer(self._window)
            if len(converted) != len(self._window):
                raise RuntimeError("Converter returned an unexpected length.")

        start, end = self._context, self._context + self.block_size
        out = converted[start:end].copy()
        out[: self._xfade] = (out[: self._xfade] * self._fade_in
                              + self._tail * (1 - self._fade_in))
        self._tail = converted[end : end + self._xfade].copy()
        return out


class OutputBuffer:
    """
    Thread-safe playback buffer with bounded delay.

    Plays silence until a block plus a safety margin of silence is queued, and
    again after running dry. When too full, the oldest audio is discarded.
    """

    def __init__(self, margin: int, max_samples: int, splice: int):
        self._margin, self._max, self._splice = margin, max_samples, max(1, splice)
        self._data = np.zeros(0, np.float32)
        self._primed = False
        self._lock = threading.Lock()
        self.underruns = 0
        self.dropped = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def write(self, audio: np.ndarray) -> None:
        with self._lock:
            if not self._primed:
                self._data = np.concatenate(
                    [self._data, np.zeros(self._margin, np.float32)])
                self._primed = True
            self._data = np.concatenate([self._data, audio.astype(np.float32)])
            excess = len(self._data) - self._max
            if excess > 0:
                n = min(self._splice, len(self._data) - excess)
                fade = np.linspace(0, 1, n, dtype=np.float32)
                old_head = self._data[:n]
                kept = self._data[excess:].copy()
                kept[:n] = kept[:n] * fade + old_head * (1 - fade)
                self._data = kept
                self.dropped += excess

    def read(self, n: int) -> np.ndarray:
        out = np.zeros(n, np.float32)
        with self._lock:
            take = min(n, len(self._data))
            out[:take] = self._data[:take]
            self._data = self._data[take:]
            if take < n and self._primed:
                self.underruns += 1
                self._primed = False
        return out


# ── Devices ──────────────────────────────────────────────────────────────────

def _sd():
    import sounddevice as sd
    return sd


def rescan_devices() -> None:
    """Pick up newly connected devices. Must not be called while streaming."""
    sd = _sd()
    sd._terminate()   # PortAudio only reads the device list on initialisation
    sd._initialize()


def list_devices(kind: str) -> list[tuple[int, str]]:
    """kind is 'input' or 'output'. Returns (index, name) pairs."""
    key = f"max_{kind}_channels"
    return [(i, d["name"]) for i, d in enumerate(_sd().query_devices()) if d[key] > 0]


def resolve_device(value, kind: str) -> int:
    """Accept an index, or part of a device name. None means the default."""
    devices = list_devices(kind)
    if value is None or value == "":
        default = _sd().default.device[0 if kind == "input" else 1]
        if default is None or default < 0:
            raise RuntimeError(f"No default {kind} device.")
        return int(default)
    if str(value).isdigit():
        if int(value) in dict(devices):
            return int(value)
        raise RuntimeError(f"Device {value} is not an {kind} device.")
    text = str(value).lower()
    exact = [i for i, name in devices if name.lower() == text]
    matches = exact or [i for i, name in devices if text in name.lower()]
    if not matches:
        raise RuntimeError(f"No {kind} device matches '{value}'.")
    if len(matches) > 1:
        raise RuntimeError(f"Several {kind} devices match '{value}'; use its number.")
    return matches[0]


def is_virtual_cable(name: str) -> bool:
    return any(c in name.lower() for c in VIRTUAL_CABLES)


def find_virtual_output() -> int | None:
    return next((i for i, n in list_devices("output") if is_virtual_cable(n)), None)


def record_voice(input_device: int, seconds: float = 10.0) -> str:
    """Record a voice sample to a temporary WAV; the caller deletes it."""
    sd = _sd()
    sr = int(sd.query_devices(input_device)["default_samplerate"])
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1,
                   dtype="float32", device=input_device, blocking=True)
    if np.abs(audio).max() < 1e-3:
        raise RuntimeError(
            "The recording is silent. Check the microphone, and allow access in "
            "System Settings > Privacy & Security > Microphone.")
    fd, path = tempfile.mkstemp(prefix="rtcc_voice_", suffix=".wav")
    os.close(fd)
    sf.write(path, audio, sr)
    return path


# ── One live session per machine ─────────────────────────────────────────────

LOCK_PATH = os.path.join(tempfile.gettempdir(), "rtcc_live.lock")


def _acquire_live_lock():
    """Stop two RTCC programs from mixing their voices into one virtual mic."""
    try:
        import fcntl
    except ImportError:  # Windows
        return None
    handle = open(LOCK_PATH, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(
            "RTCC is already live in another window or terminal. Stop it there first."
        ) from None
    return handle


# ── Live session ─────────────────────────────────────────────────────────────

class LiveSession:
    """Runs microphone → conversion → output device until stop() is called."""

    def __init__(self, streamer: StreamingConverter, input_device: int, output_device: int):
        self._streamer = streamer
        self._in_dev, self._out_dev = input_device, output_device
        self._cond = threading.Condition()
        self._pending: deque[tuple[np.ndarray, float]] = deque()
        self._pending_n = 0
        self._running = False
        self._worker: threading.Thread | None = None
        self._streams: list = []
        self._infer_ms: deque[float] = deque(maxlen=100)
        self._input_dropped = 0
        self._delay_ms = 0.0
        self._io_latency = 0.0
        self._lock_file = None
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._worker is not None:
            raise RuntimeError("A session can only be started once.")
        sd = _sd()
        in_info, out_info = sd.query_devices(self._in_dev), sd.query_devices(self._out_dev)
        if in_info["name"] == out_info["name"]:
            raise RuntimeError("Input and output are the same device; that would loop.")
        self._in_sr = int(in_info["default_samplerate"])
        self._out_sr = int(out_info["default_samplerate"])
        out_channels = min(2, out_info["max_output_channels"])
        self._lock_file = _acquire_live_lock()
        try:
            self._open(sd, out_channels)
        except Exception:
            self.stop()
            raise

    def _open(self, sd, out_channels: int) -> None:

        self._streamer.warmup()
        self._to_model = soxr.ResampleStream(self._in_sr, MODEL_SR, 1, dtype="float32")
        self._from_model = soxr.ResampleStream(MODEL_SR, self._out_sr, 1, dtype="float32")
        block_out = self._streamer.block_size * self._out_sr / MODEL_SR
        ms = self._out_sr / 1000
        self._buffer = OutputBuffer(int(JITTER_MS * ms),
                                    int(block_out + MAX_EXTRA_MS * ms), int(5 * ms))
        # More than two blocks waiting means conversion is falling behind.
        self._max_pending = int(2 * self._streamer.block_size * self._in_sr / MODEL_SR)

        self._running = True
        self._worker = threading.Thread(target=self._work, daemon=True, name="rtcc-live")
        self._worker.start()
        common = dict(dtype="float32", latency=0.05, finished_callback=self._on_finished)
        self._streams.append(sd.OutputStream(
            device=self._out_dev, samplerate=self._out_sr, channels=out_channels,
            callback=self._on_output, **common))
        self._streams.append(sd.InputStream(
            device=self._in_dev, samplerate=self._in_sr, channels=1,
            callback=self._on_input, **common))
        self._io_latency = sum(s.latency for s in self._streams)
        for stream in self._streams:
            stream.start()

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        streams, self._streams = self._streams, []
        for stream in streams:
            stream.close()
        if self._worker is not None and self._worker is not threading.current_thread():
            self._worker.join(timeout=5)
        if self._lock_file is not None:
            self._lock_file.close()
            self._lock_file = None

    def stats(self) -> dict:
        times = list(self._infer_ms)
        ms = self._out_sr / 1000
        return {
            "delay_ms": round(self._delay_ms),
            "inference_p95_ms": round(float(np.percentile(times, 95))) if times else 0,
            "dropouts": self._buffer.underruns,
            "dropped_ms": round(self._buffer.dropped / ms
                                + self._input_dropped / (self._in_sr / 1000)),
        }

    # Audio callbacks: copy only, no model work.

    def _on_input(self, indata, frames, time_info, status) -> None:
        with self._cond:
            self._pending.append((indata[:, 0].copy(), time.perf_counter()))
            self._pending_n += frames
            while self._pending_n > self._max_pending and len(self._pending) > 1:
                old, _ = self._pending.popleft()
                self._pending_n -= len(old)
                self._input_dropped += len(old)
            self._cond.notify()

    def _on_output(self, outdata, frames, time_info, status) -> None:
        outdata[:] = self._buffer.read(frames)[:, None]

    def _on_finished(self) -> None:
        if self._running:
            self._fail("An audio device stopped or was disconnected.")

    def _fail(self, message: str) -> None:
        self.error = message
        with self._cond:
            self._running = False
            self._cond.notify_all()

    def _work(self) -> None:
        try:
            self._loop()
        except Exception as exc:  # noqa: BLE001 - reported through .error
            self._fail(f"Conversion failed: {exc}")

    def _loop(self) -> None:
        size = self._streamer.block_size
        audio = np.zeros(0, np.float32)
        while True:
            with self._cond:
                while self._running and not self._pending:
                    self._cond.wait()
                if not self._running:
                    return
                chunks = [c for c, _ in self._pending]
                captured = self._pending[-1][1]
                self._pending.clear()
                self._pending_n = 0
            audio = np.concatenate(
                [audio, self._to_model.resample_chunk(np.concatenate(chunks))])

            while len(audio) >= size and self._running:
                block, audio = audio[:size], audio[size:]
                t0 = time.perf_counter()
                out = self._streamer.process(block)
                now = time.perf_counter()
                self._infer_ms.append((now - t0) * 1000)
                self._buffer.write(
                    self._from_model.resample_chunk(np.clip(out, -1.0, 1.0)))
                # Age of the newest sample just queued, plus its wait for playback.
                self._delay_ms = 1000 * (
                    (now - captured)
                    + (len(audio) + self._streamer.delay_samples) / MODEL_SR
                    + len(self._buffer) / self._out_sr
                    + self._io_latency)


def create_session(converter, reference_audio: str, source_audio: str,
                   input_device: int, output_device: int,
                   block_ms: float = DEFAULT_BLOCK_MS) -> LiveSession:
    """Build a session. source_audio is a sample of the person speaking."""
    tgt_se = converter.extract_se([reference_audio])
    src_se = converter.extract_se([source_audio])
    if converter.device == "mps":
        torch.mps.empty_cache()  # whole-file embedding leaves a large GPU cache
    streamer = StreamingConverter(
        lambda window: infer_window(converter, window, src_se, tgt_se), block_ms)
    return LiveSession(streamer, input_device, output_device)
