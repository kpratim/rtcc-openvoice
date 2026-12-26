"""
gradio_app.py — Optional browser UI for RTCC.

Install:  pip install gradio
Run:      python gradio_app.py
"""

import atexit
import os
import tempfile
import threading

import gradio as gr

import live_engine as live

try:
    from voice_cloner import VoiceCloner
except ImportError as e:
    raise SystemExit(
        "VoiceCloner not found. Run this file from the RTCC project root.\n"
        f"Original error: {e}"
    )

_cloner: VoiceCloner | None = None

def _get_cloner() -> VoiceCloner:
    global _cloner
    if _cloner is None:
        _cloner = VoiceCloner()
    return _cloner


def generate(mode: str, reference_audio: str, text: str, input_audio: str) -> str:
    if not reference_audio:
        raise gr.Error("Please upload a reference audio file.")

    cloner = _get_cloner()
    cloner.set_reference(reference_audio)
    out_path = tempfile.mktemp(suffix=".wav")

    if mode == "Text to Voice":
        if not text.strip():
            raise gr.Error("Please enter some text.")
        cloner.clone_from_text(text=text, output_path=out_path)
    else:
        if not input_audio:
            raise gr.Error("Please upload an input audio file.")
        cloner.clone_from_audio(input_audio_path=input_audio, output_path=out_path)

    return out_path


# ── Live voice changer ───────────────────────────────────────────────────────
# Audio is handled by this Python process, not by the browser.

_live_lock = threading.Lock()
_live_converter = None
_session: live.LiveSession | None = None
_recording: str | None = None


def device_choices():
    with _live_lock:
        if _session is None or not _session.running:
            if _session is not None:
                _session.stop()  # close streams left by a failed session
            live.rescan_devices()
    inputs = [(name, i) for i, name in live.list_devices("input")]
    outputs = [(name, i) for i, name in live.list_devices("output")]
    try:
        default_input = live.resolve_device(None, "input")
    except RuntimeError:
        default_input = None
    return (gr.update(choices=inputs, value=default_input),
            gr.update(choices=outputs, value=live.find_virtual_output()))


def _delete_recording() -> None:
    global _recording
    if _recording and os.path.exists(_recording):
        os.remove(_recording)
    _recording = None


atexit.register(_delete_recording)


def record_my_voice(input_device):
    """Record with Python rather than the browser."""
    global _recording
    if input_device is None:
        raise gr.Error("Please choose a microphone.")
    with _live_lock:
        if _session is not None and _session.running:
            raise gr.Error("Press Stop before recording.")
        try:
            path = live.record_voice(input_device)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        _delete_recording()
        _recording = path
    return path


def start_live(reference, source, input_device, output_device, block_ms):
    global _live_converter, _session
    if not reference or not source:
        raise gr.Error("Please add both the reference audio and a sample of your own voice.")
    if input_device is None:
        raise gr.Error("Please choose a microphone.")
    if output_device is None:
        raise gr.Error(live.NO_CABLE_HELP)
    with _live_lock:
        if _session is not None and _session.running:
            raise gr.Error("Already live. Press Stop first.")
        if _session is not None:
            _session.stop()  # close streams left by a failed session
        try:
            if _live_converter is None:
                _live_converter = live.load_live_converter()
            session = live.create_session(
                _live_converter, reference, source, input_device, output_device, block_ms)
            session.start()
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        _session = session
    return live_status_text()


def stop_live():
    global _session
    with _live_lock:
        if _session is not None:
            _session.stop()
            _session = None
    return live_status_text()


def live_status_text() -> str:
    session = _session
    if session is None:
        return "Stopped"
    if session.error:
        return f"Stopped: {session.error}"
    s = session.stats()
    return (f"LIVE | delay ~{s['delay_ms']} ms | inference p95 {s['inference_p95_ms']} ms | "
            f"dropouts {s['dropouts']} | skipped {s['dropped_ms']} ms")


with gr.Blocks(title="RTCC – Voice Cloner") as demo:
    gr.Markdown("# 🎙️ RTCC — Voice Cloner\nClone any voice in your browser.")

    with gr.Tab("Files"):
        mode = gr.Dropdown(
            choices=["Text to Voice", "Audio to Voice"],
            value="Text to Voice",
            label="Mode",
        )

        reference_audio = gr.Audio(
            sources=["upload"], type="filepath",
            label="Reference Audio (voice to clone)",
        )

        # Both start visible=True — Gradio only reliably passes values for
        # components that were visible when the page first loaded.
        # We hide the inactive one immediately via JS after load (see demo.load).
        text_input = gr.Textbox(
            label="Text", placeholder="Enter text to synthesise…",
            lines=3, visible=True,
        )
        input_audio = gr.Audio(
            sources=["upload"], type="filepath",
            label="Input Audio (content to convert)",
            visible=True,   # must start True — see note above
        )

        def sync_visibility(selected_mode):
            is_text = selected_mode == "Text to Voice"
            return gr.update(visible=is_text), gr.update(visible=not is_text)

        # Hide the right field on dropdown change AND on initial page load
        mode.change(sync_visibility, inputs=mode, outputs=[text_input, input_audio])
        demo.load(sync_visibility, inputs=mode, outputs=[text_input, input_audio])

        btn = gr.Button("🔊 Generate", variant="primary")
        output_audio = gr.Audio(label="Output", autoplay=True)

        btn.click(
            fn=generate,
            inputs=[mode, reference_audio, text_input, input_audio],
            outputs=output_audio,
        )

    with gr.Tab("Live"):
        gr.Markdown(
            "Speak into your microphone; the converted voice goes to the output device. "
            "In Zoom/Meet, choose that device (e.g. **BlackHole 2ch**) as the microphone. "
            "Only use voices you have permission to use."
        )
        with gr.Row():
            live_input = gr.Dropdown(label="Microphone")
            live_output = gr.Dropdown(label="Output (virtual microphone)")
        # Plain file pickers: the browser's audio recorder and waveform player
        # can hang the page.
        with gr.Row():
            live_reference = gr.File(
                label="Reference Audio (voice to clone)", type="filepath",
                file_types=["audio"], height=140)
            with gr.Column():
                live_source = gr.File(
                    label="Your own voice (about 10 seconds)", type="filepath",
                    file_types=["audio"], height=140)
                record_btn = gr.Button("Record my voice (10 s) - press, then speak")
        live_block = gr.Slider(200, 800, value=400, step=50, label="Block size (ms)",
                               info="Smaller = less delay, more load")
        with gr.Row():
            start_btn = gr.Button("Start", variant="primary")
            stop_btn = gr.Button("Stop", variant="stop")
            refresh_btn = gr.Button("Refresh devices")
        live_status = gr.Textbox(label="Status", interactive=False)

        demo.load(device_choices, outputs=[live_input, live_output])
        refresh_btn.click(device_choices, outputs=[live_input, live_output])
        record_btn.click(record_my_voice, inputs=live_input, outputs=live_source)
        start_btn.click(
            start_live,
            inputs=[live_reference, live_source, live_input, live_output, live_block],
            outputs=live_status)
        stop_btn.click(stop_live, outputs=live_status)
        gr.Timer(2).tick(live_status_text, outputs=live_status, show_progress="hidden")


if __name__ == "__main__":
    # Fixed port: otherwise a second copy silently moves to another port, and
    # the browser keeps showing the old one.
    port = int(os.environ.get("GRADIO_SERVER_PORT", 7860))
    try:
        demo.launch(server_port=port)
    except OSError as exc:
        raise SystemExit(
            f"Could not start on port {port}: {exc}\n"
            "If RTCC is already running in another terminal, press Ctrl+C there first."
        )
