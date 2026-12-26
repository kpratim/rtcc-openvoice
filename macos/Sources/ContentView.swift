import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @ObservedObject var engine: Engine

    private var busy: Bool { engine.state != .idle }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            if let error = engine.error { notice(error, color: .red) }
            if engine.state != .offline && engine.cable == nil {
                notice("BlackHole is missing. In Terminal run “brew install blackhole-2ch”, then restart the Mac.",
                       color: .orange)
            }
            mainButton
            Divider()
            settings.disabled(busy)
            Divider()
            meetHelp
            footer
        }
        .padding(16)
        .frame(width: 330)
        .onAppear {
            engine.reloadVoices()
            if engine.state == .idle { engine.refreshDevices() }
        }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Circle().fill(statusColor).frame(width: 10, height: 10)
            Text(statusText).font(.headline)
            Spacer()
            if engine.state == .live {
                Text("\(Double(engine.delayMs) / 1000, specifier: "%.1f") s delay · \(engine.dropouts) dropouts")
                    .font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
        }
    }

    private var mainButton: some View {
        Button {
            switch engine.state {
            case .live: engine.stop()
            case .offline: engine.launch()
            default: engine.start()
            }
        } label: {
            Text(buttonText).frame(maxWidth: .infinity)
        }
        .buttonStyle(.borderedProminent)
        .controlSize(.large)
        .tint(engine.state == .live ? .red : .accentColor)
        .disabled(!(engine.canStart || engine.state == .live
                    || (engine.state == .offline && engine.error != nil)))
    }

    private var settings: some View {
        Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 10) {
            GridRow {
                Text("Voice")
                HStack {
                    Picker("Voice", selection: $engine.voice) {
                        if engine.voices.isEmpty { Text("None yet").tag("") }
                        ForEach(engine.voices, id: \.lastPathComponent) {
                            Text($0.deletingPathExtension().lastPathComponent).tag($0.lastPathComponent)
                        }
                    }
                    .labelsHidden()
                    Button("Add…", action: chooseVoice)
                }
            }
            GridRow {
                Text("My voice")
                HStack {
                    Image(systemName: engine.hasMyVoice ? "checkmark.circle.fill" : "exclamationmark.circle")
                        .foregroundStyle(engine.hasMyVoice ? .green : .orange)
                    Button(engine.hasMyVoice ? "Record again (10 s)" : "Record (10 s)",
                           action: engine.recordMyVoice)
                        .disabled(engine.microphone.isEmpty)
                }
            }
            GridRow {
                Text("Microphone")
                Picker("Microphone", selection: $engine.microphone) {
                    if engine.inputs.isEmpty { Text("None found").tag(engine.microphone) }
                    ForEach(engine.inputs, id: \.self) { Text($0).tag($0) }
                }
                .labelsHidden()
            }
            GridRow {
                Text("Priority")
                Picker("Priority", selection: $engine.blockMs) {
                    Text("Less delay").tag(300)
                    Text("Balanced").tag(400)
                    Text("Fewer dropouts").tag(600)
                }
                .labelsHidden()
            }
            GridRow {
                Toggle("Make it the Mac's default mic while live", isOn: $engine.switchDefaultMic)
                    .gridCellColumns(2)
            }
        }
    }

    private var meetHelp: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("In Google Meet: Settings > Audio > Microphone > **\(engine.cable ?? "BlackHole 2ch")**. Use headphones as speaker.")
            Text("Only use voices you have permission to use.")
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
    }

    private var footer: some View {
        HStack {
            Button("Open Google Meet") {
                NSWorkspace.shared.open(URL(string: "https://meet.google.com")!)
            }
            Spacer()
            Button("Quit") { NSApp.terminate(nil) }
        }
    }

    private func notice(_ text: String, color: Color) -> some View {
        Label(text, systemImage: "exclamationmark.triangle.fill")
            .font(.callout)
            .foregroundStyle(color)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var statusText: String {
        switch engine.state {
        case .offline: return engine.error == nil ? "Opening…" : "Not running"
        case .idle: return engine.canStart ? "Ready" : "Setup needed"
        case .recording: return "Recording: speak normally (\(engine.secondsLeft) s)"
        case .starting: return "Starting…"
        case .live: return "LIVE"
        }
    }

    private var statusColor: Color {
        switch engine.state {
        case .offline: return .gray
        case .idle: return engine.canStart ? .green : .orange
        case .recording, .starting: return .yellow
        case .live: return .red
        }
    }

    private var buttonText: String {
        switch engine.state {
        case .live: return "Stop"
        case .starting: return "Starting…"
        case .offline where engine.error != nil: return "Try again"
        default: return "Start"
        }
    }

    private func chooseVoice() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        panel.message = "Choose a clean recording of the voice to use"
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url { engine.addVoice(from: url) }
    }
}
