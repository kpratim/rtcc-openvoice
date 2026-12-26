#!/usr/bin/env python3
"""
live_server.py — control server for the RTCC menu bar app
---------------------------------------------------------
The app starts this process and exchanges one JSON object per line:

  stdin   {"cmd": "devices"}
          {"cmd": "record", "input": NAME, "path": WAV}
          {"cmd": "start", "input": NAME, "reference": PATH, "source": PATH, "block_ms": 400}
          {"cmd": "stop"}
  stdout  {"event": "status", "state": "idle|recording|starting|live", ...}
          {"event": "devices", "inputs": [...], "default_input": NAME, "cable": NAME|null}
          {"event": "recorded", "path": WAV}
          {"event": "error", "message": TEXT}

A pipe is used rather than a network port, so nothing else can control the
microphone, and the process ends by itself when the app quits or crashes.
"""

import json
import os
import queue
import shutil
import sys
import threading
import time

import live_engine as live

RECORD_SECONDS = 10


class Controller:
    """Runs commands one at a time and reports through `emit`."""

    def __init__(self, emit):
        self._emit = emit
        self._lock = threading.RLock()
        self._converter = None
        self._session: live.LiveSession | None = None
        self._state = "idle"
        self._record_end = 0.0

    def handle(self, message: dict) -> None:
        handler = {"devices": self._devices, "record": self._record,
                   "start": self._start, "stop": self._stop}.get(message.get("cmd"))
        try:
            if handler is None:
                raise ValueError(f"Unknown command: {message.get('cmd')}")
            handler(message)
        except Exception as exc:  # noqa: BLE001 - shown to the user by the app
            if self._session is None:
                self._state = "idle"
            self._emit({"event": "error", "message": str(exc)})
        self.report()

    def report(self) -> None:
        """Send the current status; also notices a session that has failed."""
        with self._lock:
            session = self._session
            if session is not None and not session.running:
                self._close()
                self._emit({"event": "error",
                            "message": session.error or "The live session stopped."})
            status = {"event": "status", "state": self._state}
            if self._session is not None:
                status.update(self._session.stats())
            if self._state == "recording":
                status["seconds_left"] = max(0, round(self._record_end - time.monotonic()))
            self._emit(status)

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        if self._session is not None:
            self._session.stop()
            self._session = None
        self._state = "idle"

    def _rescan(self) -> None:
        if self._session is None:
            live.rescan_devices()

    def _require_idle(self) -> None:
        if self._session is not None:
            raise RuntimeError("Stop the voice changer first.")

    def _devices(self, _message) -> None:
        self._rescan()
        inputs = [n for _, n in live.list_devices("input") if not live.is_virtual_cable(n)]
        try:
            default = dict(live.list_devices("input"))[live.resolve_device(None, "input")]
        except (RuntimeError, KeyError):
            default = None
        if default not in inputs:  # none, or the virtual cable itself
            default = next((n for n in inputs if "macbook" in n.lower()),
                           inputs[0] if inputs else None)
        cable = live.find_virtual_output()
        self._emit({"event": "devices", "inputs": inputs, "default_input": default,
                    "cable": None if cable is None
                    else dict(live.list_devices("output"))[cable]})

    def _record(self, message) -> None:
        self._require_idle()
        self._rescan()
        device = live.resolve_device(message["input"], "input")
        self._record_end = time.monotonic() + RECORD_SECONDS
        self._state = "recording"
        self.report()
        try:
            shutil.move(live.record_voice(device, RECORD_SECONDS), message["path"])
        finally:
            self._state = "idle"
        self._emit({"event": "recorded", "path": message["path"]})

    def _start(self, message) -> None:
        self._require_idle()
        self._rescan()
        input_device = live.resolve_device(message["input"], "input")
        output_device = live.find_virtual_output()
        if output_device is None:
            raise RuntimeError(live.NO_CABLE_HELP)
        for key in ("reference", "source"):
            if not os.path.isfile(message[key]):
                raise FileNotFoundError(f"Voice file not found: {message[key]}")
        self._state = "starting"
        self.report()
        if self._converter is None:
            self._converter = live.load_live_converter()
        session = live.create_session(
            self._converter, message["reference"], message["source"],
            input_device, output_device, message.get("block_ms", live.DEFAULT_BLOCK_MS))
        session.start()
        with self._lock:
            self._session = session
            self._state = "live"

    def _stop(self, _message) -> None:
        self.close()


def main() -> None:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    # Keep the real stdout for messages; libraries print to stderr (the log).
    out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    write_lock = threading.Lock()

    def emit(event: dict) -> None:
        with write_lock:
            try:
                out.write(json.dumps(event) + "\n")
            except OSError:
                os._exit(0)  # the app is gone

    controller = Controller(emit)
    commands: queue.Queue = queue.Queue()

    def work() -> None:
        while True:
            controller.handle(commands.get())

    def tick() -> None:
        while True:
            time.sleep(1)
            controller.report()

    commands.put({"cmd": "devices"})
    for target in (work, tick):
        threading.Thread(target=target, daemon=True).start()

    for line in sys.stdin:
        try:
            message = json.loads(line)
        except ValueError:
            emit({"event": "error", "message": "Malformed command."})
            continue
        commands.put(message)
    # stdin closed: the app quit or crashed. Exit even if a command is running.
    os._exit(0)


if __name__ == "__main__":
    main()
