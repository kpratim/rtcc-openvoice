#!/bin/bash
# Builds macos/build/RTCC.app for this Mac. It uses the Python setup in this
# project folder, so rebuild if the folder moves.
set -euo pipefail
cd "$(dirname "$0")"
PROJECT="$(cd .. && pwd)"
APP=build/RTCC.app

if pgrep -xq RTCC; then
    echo "RTCC is running. Quit it from the menu bar first." >&2
    exit 1
fi

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"
swiftc -O -swift-version 5 -target arm64-apple-macosx14.0 \
    Sources/*.swift -o "$APP/Contents/MacOS/RTCC"

PLIST="$APP/Contents/Info.plist"
plutil -create xml1 "$PLIST"
add() { plutil -insert "$1" "-$2" "$3" "$PLIST"; }
add CFBundleIdentifier string local.rtcc.menubar
add CFBundleName string RTCC
add CFBundleExecutable string RTCC
add CFBundlePackageType string APPL
add CFBundleShortVersionString string 1.0
add LSMinimumSystemVersion string 14.0
add LSUIElement bool true
add NSMicrophoneUsageDescription string "RTCC converts your microphone into the voice you choose."
add RTCCProjectDir string "$PROJECT"

codesign --force --sign - "$APP"
echo "Built: $PROJECT/macos/$APP"
