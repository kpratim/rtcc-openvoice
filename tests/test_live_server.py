import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

import live_engine as le  # noqa: E402
import live_server  # noqa: E402
from test_live_engine import FakeSd  # noqa: E402


@pytest.fixture
def server(monkeypatch, tmp_path):
    fake = FakeSd()
    fake.default = type("Default", (), {"device": [0, 1]})
    fake._terminate = fake._initialize = lambda: None
    monkeypatch.setattr(le, "_sd", lambda: fake)
    monkeypatch.setattr(le, "LOCK_PATH", str(tmp_path / "lock"))
    monkeypatch.setattr(le, "load_live_converter", lambda: None)
    monkeypatch.setattr(le, "create_session", lambda c, r, s, i, o, b: le.LiveSession(
        le.StreamingConverter(lambda w: w.copy(), b), i, o))
    events = []
    controller = live_server.Controller(events.append)
    voice = tmp_path / "voice.wav"
    voice.write_bytes(b"x")
    start = {"cmd": "start", "input": "Mic", "reference": str(voice), "source": str(voice)}
    yield controller, events, start, fake, tmp_path
    controller.close()


def _errors(events):
    return [e["message"] for e in events if e["event"] == "error"]


def _states(events):
    return [e["state"] for e in events if e["event"] == "status"]


def test_devices_hides_virtual_cable_from_inputs(server):
    c, events, _, fake, _ = server
    fake.default.device = [1, 1]
    c.handle({"cmd": "devices"})
    assert events[0] == {"event": "devices", "inputs": ["Mic"],
                         "default_input": "Mic", "cable": "BlackHole 2ch"}


def test_start_and_stop(server):
    c, events, start, _, _ = server
    c.handle(start)
    assert _states(events) == ["starting", "live"]
    assert "delay_ms" in events[-1]
    c.handle(start)
    assert "Stop the voice changer first." in _errors(events)
    assert events[-1]["state"] == "live"
    c.handle({"cmd": "stop"})
    assert events[-1] == {"event": "status", "state": "idle"}


def test_start_errors_return_to_idle(server):
    c, events, start, fake, _ = server
    c.handle({**start, "reference": "/missing.wav"})
    c.handle({"cmd": "bogus"})
    fake.devices[1]["name"] = "Speakers"
    c.handle(start)
    errors = _errors(events)
    assert "not found" in errors[0] and "Unknown" in errors[1] and "BlackHole" in errors[2].replace("blackhole", "BlackHole")
    assert events[-1]["state"] == "idle"


def test_lost_device_is_reported_once(server):
    c, events, start, _, _ = server
    c.handle(start)
    c._session._on_finished()
    c.report()
    c.report()
    assert len(_errors(events)) == 1 and "disconnected" in _errors(events)[0]
    assert events[-1]["state"] == "idle"


def test_second_program_cannot_go_live(server):
    c, events, start, _, _ = server
    other = le.LiveSession(le.StreamingConverter(lambda w: w.copy()), 0, 1)
    other.start()
    c.handle(start)
    assert "already live" in _errors(events)[0]
    other.stop()
    c.handle(start)
    assert events[-1]["state"] == "live"


def test_record_saves_to_path(server, monkeypatch):
    c, events, _, _, tmp = server
    recorded = tmp / "tmp.wav"
    recorded.write_bytes(b"voice")
    monkeypatch.setattr(le, "record_voice", lambda d, s: str(recorded))
    c.handle({"cmd": "record", "input": "Mic", "path": str(tmp / "me.wav")})
    assert (tmp / "me.wav").read_bytes() == b"voice"
    assert {"event": "recorded", "path": str(tmp / "me.wav")} in events


def test_process_speaks_json_and_exits_when_app_goes_away():
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "live_server.py")],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    try:
        assert json.loads(p.stdout.readline())["event"] in ("devices", "error", "status")
        p.stdin.close()
        assert p.wait(timeout=5) == 0
    finally:
        p.kill()
