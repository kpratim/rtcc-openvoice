import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    let engine: Engine = {
        let project = Bundle.main.object(forInfoDictionaryKey: "RTCCProjectDir") as? String ?? ""
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return Engine(projectDir: URL(fileURLWithPath: project),
                      dataDir: support.appendingPathComponent("RTCC", isDirectory: true))
    }()

    func applicationDidFinishLaunching(_ notification: Notification) { engine.launch() }
    func applicationWillTerminate(_ notification: Notification) { engine.shutdown() }
}

@main
struct RTCCApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        MenuBarExtra {
            ContentView(engine: delegate.engine)
        } label: {
            MenuBarIcon(engine: delegate.engine)
        }
        .menuBarExtraStyle(.window)
    }
}

private struct MenuBarIcon: View {
    @ObservedObject var engine: Engine

    var body: some View {
        Image(systemName: engine.state == .live ? "waveform.circle.fill" : "waveform")
            .accessibilityLabel(engine.state == .live ? "RTCC, live" : "RTCC")
    }
}
