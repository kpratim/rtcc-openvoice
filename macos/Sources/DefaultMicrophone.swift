import CoreAudio
import Foundation

/// Temporarily makes the virtual cable the Mac's default microphone.
/// The original device is saved so it can be restored even after a crash.
enum DefaultMicrophone {
    private static let key = "originalMicrophoneUID"

    static func use(deviceNamed name: String, _ defaults: UserDefaults) {
        guard let current = defaultInput(),
              let target = devices().first(where: { string($0, kAudioObjectPropertyName) == name }),
              current != target,
              let uid = string(current, kAudioDevicePropertyDeviceUID),
              setDefaultInput(target) else { return }
        defaults.set(uid, forKey: key)
    }

    static func restore(_ defaults: UserDefaults) {
        guard let uid = defaults.string(forKey: key) else { return }
        guard let original = devices().first(where: {
            string($0, kAudioDevicePropertyDeviceUID) == uid
        }) else { return }  // unplugged: keep the note and try again later
        if setDefaultInput(original) { defaults.removeObject(forKey: key) }
    }

    private static func address(_ selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                   mElement: kAudioObjectPropertyElementMain)
    }

    private static func defaultInput() -> AudioDeviceID? {
        var a = address(kAudioHardwarePropertyDefaultInputDevice)
        var id = AudioDeviceID(0), size = UInt32(MemoryLayout<AudioDeviceID>.size)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &a, 0, nil, &size, &id)
        return status == noErr && id != 0 ? id : nil
    }

    private static func setDefaultInput(_ device: AudioDeviceID) -> Bool {
        var a = address(kAudioHardwarePropertyDefaultInputDevice)
        var id = device
        return AudioObjectSetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &a, 0, nil,
            UInt32(MemoryLayout<AudioDeviceID>.size), &id) == noErr
    }

    private static func devices() -> [AudioDeviceID] {
        var a = address(kAudioHardwarePropertyDevices)
        var size: UInt32 = 0
        let system = AudioObjectID(kAudioObjectSystemObject)
        guard AudioObjectGetPropertyDataSize(system, &a, 0, nil, &size) == noErr else { return [] }
        var ids = [AudioDeviceID](repeating: 0, count: Int(size) / MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(system, &a, 0, nil, &size, &ids) == noErr else { return [] }
        return ids
    }

    private static func string(_ device: AudioDeviceID, _ selector: AudioObjectPropertySelector) -> String? {
        var a = address(selector)
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(device, &a, 0, nil, &size, &value) == noErr else { return nil }
        return value?.takeRetainedValue() as String?
    }
}
