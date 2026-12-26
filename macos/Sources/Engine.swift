import AVFoundation
import Combine
import Foundation

/// Runs live_server.py as a child process and mirrors its state.
/// Closing the pipe (quit or crash) makes the server exit by itself.
final class Engine: ObservableObject {
    enum State: String { case offline, idle, recording, starting, live }

    @Published private(set) var state: State = .offline
    @Published private(set) var inputs: [String] = []
    @Published private(set) var cable: String?
    @Published private(set) var delayMs = 0
    @Published private(set) var dropouts = 0
    @Published private(set) var secondsLeft = 0
    @Published private(set) var voices: [URL] = []
    @Published private(set) var hasMyVoice = false
    @Published var error: String?

    @Published var microphone: String { didSet { defaults.set(microphone, forKey: "microphone") } }
    @Published var voice: String { didSet { defaults.set(voice, forKey: "voice") } }
    @Published var blockMs: Int { didSet { defaults.set(blockMs, forKey: "blockMs") } }
    @Published var switchDefaultMic: Bool {
        didSet { defaults.set(switchDefaultMic, forKey: "switchDefaultMic") }
    }

    let voicesFolder: URL
    private let myVoice: URL
    private let projectDir: URL
    private let defaults: UserDefaults
    private var process: Process?
    private var input: FileHandle?
    private var buffer = Data()

    init(projectDir: URL, dataDir: URL, defaults: UserDefaults = .standard) {
        self.projectDir = projectDir
        self.defaults = defaults
        voicesFolder = dataDir.appendingPathComponent("Voices", isDirectory: true)
        myVoice = dataDir.appendingPathComponent("my_voice.wav")
        microphone = defaults.string(forKey: "microphone") ?? ""
        voice = defaults.string(forKey: "voice") ?? ""
        blockMs = defaults.object(forKey: "blockMs") as? Int ?? 400
        switchDefaultMic = defaults.bool(forKey: "switchDefaultMic")
        try? FileManager.default.createDirectory(at: voicesFolder, withIntermediateDirectories: true)
        signal(SIGPIPE, SIG_IGN)
        DefaultMicrophone.restore(defaults)  // in case the app crashed while live
        reloadVoices()
    }

    var canStart: Bool {
        state == .idle && cable != nil && hasMyVoice && !microphone.isEmpty && !voice.isEmpty
    }

    // MARK: Actions

    func launch() {
        guard process == nil else { return }
        error = nil
        let python = projectDir.appendingPathComponent("rtcc-venv/bin/python")
        let script = projectDir.appendingPathComponent("live_server.py")
        guard FileManager.default.isExecutableFile(atPath: python.path),
              FileManager.default.fileExists(atPath: script.path) else {
            error = "RTCC was not found in \(projectDir.path). Rebuild the app from the project folder."
            return
        }
        let p = Process(), stdin = Pipe(), stdout = Pipe()
        p.executableURL = python
        p.arguments = ["-W", "ignore", script.path]
        p.currentDirectoryURL = projectDir
        p.standardInput = stdin
        p.standardOutput = stdout
        p.standardError = Self.openLog() ?? FileHandle.nullDevice
        buffer.removeAll()
        stdout.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil; return }
            DispatchQueue.main.async { self?.receive(data) }
        }
        p.terminationHandler = { [weak self] finished in
            DispatchQueue.main.async { self?.serverEnded(finished) }
        }
        do {
            try p.run()
            process = p
            input = stdin.fileHandleForWriting
        } catch {
            self.error = "Could not start the voice server: \(error.localizedDescription)"
        }
    }

    func shutdown() {
        DefaultMicrophone.restore(defaults)
        guard let p = process else { return }
        process = nil
        p.terminationHandler = nil
        try? input?.close()
        let deadline = Date().addingTimeInterval(2)
        while p.isRunning && Date() < deadline { usleep(20_000) }
        if p.isRunning { p.terminate() }
    }

    func start() {
        error = nil
        withMicrophoneAccess { [self] in
            send(["cmd": "start", "input": microphone, "source": myVoice.path,
                  "reference": voicesFolder.appendingPathComponent(voice).path,
                  "block_ms": blockMs])
        }
    }

    func stop() {
        error = nil
        send(["cmd": "stop"])
    }

    func refreshDevices() { send(["cmd": "devices"]) }

    func recordMyVoice() {
        error = nil
        withMicrophoneAccess { [self] in
            send(["cmd": "record", "input": microphone, "path": myVoice.path])
        }
    }

    func addVoice(from source: URL) {
        let target = voicesFolder.appendingPathComponent(source.lastPathComponent)
        do {
            if source.standardizedFileURL != target.standardizedFileURL {
                if FileManager.default.fileExists(atPath: target.path) {
                    throw CocoaError(.fileWriteFileExists)
                }
                try FileManager.default.copyItem(at: source, to: target)
            }
            voice = target.lastPathComponent
            reloadVoices()
        } catch CocoaError.fileWriteFileExists {
            error = "A voice named “\(target.lastPathComponent)” is already saved. Rename the file first."
        } catch {
            self.error = "Could not add the voice: \(error.localizedDescription)"
        }
    }

    func reloadVoices() {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: voicesFolder, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []
        voices = files.sorted { $0.lastPathComponent < $1.lastPathComponent }
        if !voices.contains(where: { $0.lastPathComponent == voice }) {
            voice = voices.first?.lastPathComponent ?? ""
        }
        hasMyVoice = FileManager.default.fileExists(atPath: myVoice.path)
    }

    // MARK: Server messages

    private func send(_ message: [String: Any]) {
        guard process != nil, let input,
              var data = try? JSONSerialization.data(withJSONObject: message) else {
            launch()
            return
        }
        data.append(0x0A)
        do { try input.write(contentsOf: data) } catch {
            self.error = "The voice server is not responding. Try again."
        }
    }

    private func receive(_ data: Data) {
        buffer.append(data)
        while let end = buffer.firstIndex(of: 0x0A) {
            let line = buffer[buffer.startIndex..<end]
            if let event = try? JSONSerialization.jsonObject(with: line) as? [String: Any] {
                handle(event)
            }
            buffer.removeSubrange(buffer.startIndex...end)
        }
    }

    private func handle(_ event: [String: Any]) {
        switch event["event"] as? String {
        case "status":
            setState(State(rawValue: event["state"] as? String ?? "") ?? .idle)
            delayMs = event["delay_ms"] as? Int ?? 0
            dropouts = event["dropouts"] as? Int ?? 0
            secondsLeft = event["seconds_left"] as? Int ?? 0
        case "devices":
            inputs = event["inputs"] as? [String] ?? []
            cable = event["cable"] as? String
            if !inputs.contains(microphone) {
                microphone = event["default_input"] as? String ?? ""
            }
        case "recorded":
            reloadVoices()
        case "error":
            error = event["message"] as? String
        default:
            break
        }
    }

    private func setState(_ new: State) {
        guard new != state else { return }
        if new == .live, switchDefaultMic, let cable {
            DefaultMicrophone.use(deviceNamed: cable, defaults)
        } else if state == .live {
            DefaultMicrophone.restore(defaults)
        }
        state = new
    }

    private func serverEnded(_ finished: Process) {
        guard finished === process else { return }
        process = nil
        input = nil
        setState(.offline)
        error = "The voice server stopped. Details are in \(Self.logURL.path)."
    }

    private func withMicrophoneAccess(_ action: @escaping () -> Void) {
        AVCaptureDevice.requestAccess(for: .audio) { [self] granted in
            DispatchQueue.main.async { [self] in
                if granted { action() } else {
                    error = "Allow RTCC in System Settings > Privacy & Security > Microphone."
                }
            }
        }
    }

    // MARK: Log

    static let logURL = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Logs/RTCC.log")

    private static func openLog() -> FileHandle? {
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        return try? FileHandle(forWritingTo: logURL)
    }
}
