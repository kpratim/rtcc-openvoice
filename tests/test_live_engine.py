import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_engine as le  # noqa: E402


def _signal(n):
    return (np.random.default_rng(1).standard_normal(n) * 0.2).astype(np.float32)


def test_stream_keeps_every_sample_once():
    s = le.StreamingConverter(lambda w: w.copy(), block_ms=200)
    x = _signal(s.block_size * 12)
    y = np.concatenate([s.process(b) for b in x.reshape(-1, s.block_size)])
    d = s.delay_samples
    np.testing.assert_allclose(y[d:], x[:-d], atol=1e-6)
    assert not y[:d].any()


def test_silence_skips_inference():
    calls = []
    s = le.StreamingConverter(lambda w: calls.append(1) or w.copy(), block_ms=200)
    assert not s.process(np.zeros(s.block_size, np.float32)).any()
    assert not calls
    s.process(_signal(s.block_size))
    assert calls


def test_rejects_bad_sizes():
    with pytest.raises(ValueError):
        le.StreamingConverter(lambda w: w, block_ms=10)
    s = le.StreamingConverter(lambda w: w)
    with pytest.raises(ValueError):
        s.process(np.zeros(3, np.float32))


def test_buffer_underrun_is_silence_then_recovers():
    b = le.OutputBuffer(margin=10, max_samples=1000, splice=5)
    assert not b.read(50).any()
    assert b.underruns == 0                      # not started yet
    b.write(np.ones(20))
    np.testing.assert_array_equal(b.read(40), [0] * 10 + [1] * 20 + [0] * 10)
    assert b.underruns == 1
    b.write(np.ones(20))
    np.testing.assert_array_equal(b.read(30), [0] * 10 + [1] * 20)


def test_buffer_backlog_is_bounded_and_keeps_newest():
    b = le.OutputBuffer(margin=0, max_samples=100, splice=5)
    for i in range(10):
        b.write(np.full(50, i, np.float32))
    assert len(b) == 100
    assert b.dropped == 400
    assert b.read(100)[-1] == 9


class FakeSd:
    """Drives the callbacks by hand in place of real audio devices."""

    def __init__(self, in_name="Mic", out_name="BlackHole 2ch"):
        self.devices = [
            dict(name=in_name, max_input_channels=1, max_output_channels=0,
                 default_samplerate=48000.0),
            dict(name=out_name, max_input_channels=2, max_output_channels=2,
                 default_samplerate=48000.0),
        ]

    def query_devices(self, i=None):
        return self.devices if i is None else self.devices[i]

    def _stream(self, **kw):
        class Stream:
            latency = 0.01
            start = close = lambda self: None
        return Stream()

    InputStream = OutputStream = _stream


def _session(monkeypatch, infer, sd=None):
    monkeypatch.setattr(le, "_sd", lambda: sd or FakeSd())
    return le.LiveSession(le.StreamingConverter(infer, block_ms=100), 0, 1)


def _feed(session, x, pace=0.0):
    out = []
    for chunk in x.reshape(-1, 480):
        session._on_input(chunk[:, None], 480, None, None)
        buf = np.zeros((480, 2), np.float32)
        session._on_output(buf, 480, None, None)
        out.append(buf[:, 0])
        time.sleep(pace)
    return np.concatenate(out)


def test_session_passes_audio(monkeypatch):
    s = _session(monkeypatch, lambda w: w.copy())
    s.start()
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000).astype(np.float32)
    y = _feed(s, tone, pace=0.01)
    s.stop()
    assert s.error is None
    assert np.sqrt(np.mean(y[-14400:] ** 2)) == pytest.approx(0.3 / np.sqrt(2), rel=0.1)


def test_slow_model_never_leaks_mic_and_stays_bounded(monkeypatch):
    def slow(window):
        time.sleep(0.3)
        return np.zeros_like(window)
    s = _session(monkeypatch, slow)
    s.start()
    y = _feed(s, _signal(48000), pace=0.005)
    assert s._pending_n <= s._max_pending
    assert s.stats()["dropped_ms"] > 0
    s.stop()
    assert not y.any()


def test_model_failure_is_reported_and_silent(monkeypatch):
    def broken(window):
        if window.any():
            raise RuntimeError("boom")
        return window
    s = _session(monkeypatch, broken)
    s.start()
    y = _feed(s, _signal(24000), pace=0.002)
    assert "boom" in s.error and not s.running and not y.any()
    s.stop()


def test_same_device_is_refused(monkeypatch):
    s = _session(monkeypatch, lambda w: w, FakeSd("BlackHole 2ch", "BlackHole 2ch"))
    with pytest.raises(RuntimeError, match="same device"):
        s.start()


def test_device_lookup(monkeypatch):
    monkeypatch.setattr(le, "_sd", lambda: FakeSd())
    assert le.find_virtual_output() == 1
    assert le.resolve_device("blackhole", "output") == 1
    assert le.resolve_device("0", "input") == 0
    with pytest.raises(RuntimeError):
        le.resolve_device("0", "output")
    with pytest.raises(RuntimeError):
        le.resolve_device("nope", "input")
