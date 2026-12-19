#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_NAME="MacFlash.app"
OUT="${DIR}/${APP_NAME}"
mkdir -p "${OUT}/Contents/MacOS" "${OUT}/Contents/Resources"

cat > "${OUT}/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>MacFlashMenuBar</string>
  <key>CFBundleIdentifier</key><string>dev.macflash.menubar</string>
  <key>CFBundleName</key><string>MacFlash</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.2.0</string>
  <key>LSUIElement</key><true/>
</dict>
</plist>
EOF

swiftc -O -parse-as-library \
  -framework SwiftUI -framework AppKit \
  "${DIR}/MacFlashMenuBar.swift" \
  -o "${OUT}/Contents/MacOS/MacFlashMenuBar"

echo "Built ${OUT}"
