#!/usr/bin/env bash
# Build ALBart.app, a double-clickable launcher for the Control Center (macOS).
#
#   launcher/install.sh [--dock] [DEST]
#
# DEST defaults to /Applications/ALBart.app. --dock also adds it to the Dock
# (once; a second run does not add it again). Re-run after moving the
# checkout: the app records the checkout's absolute path when it is built.
#
# The app is the AppleScript in launcher/ALBart.applescript, compiled with
# osacompile and given icon/ALBart.icns. osacompile also writes an asset
# catalog (Assets.car, named by CFBundleIconName) holding the generic script
# icon, which macOS prefers to applet.icns, so both are removed. Editing the
# bundle breaks osacompile's ad-hoc signature, so it is signed again.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DOCK=0
DEST="/Applications/ALBart.app"
for arg in "$@"; do
    case "$arg" in
        --dock) DOCK=1 ;;
        -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "Unknown option: $arg" >&2; exit 2 ;;
        *) DEST="$arg" ;;
    esac
done

if [[ "$(uname)" != "Darwin" ]]; then
    echo "The launcher is macOS only." >&2
    exit 1
fi
if [[ "$DEST" != *.app ]]; then
    echo "DEST must end in .app: $DEST" >&2
    exit 2
fi
if [[ "$REPO" == *'"'* || "$REPO" == *'\'* ]]; then
    echo "The checkout path contains a quote or backslash; move it first: $REPO" >&2
    exit 1
fi

# Replace an earlier build, but never an app that is not an AppleScript applet.
if [[ -e "$DEST" ]]; then
    if [[ ! -f "$DEST/Contents/Resources/Scripts/main.scpt" ]]; then
        echo "$DEST exists and is not an ALBart launcher; not replacing it." >&2
        exit 1
    fi
    rm -rf "$DEST"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
sed "s|__ALBART_DIR__|$REPO|" "$REPO/launcher/ALBart.applescript" > "$TMP/ALBart.applescript"
osacompile -o "$DEST" "$TMP/ALBart.applescript"

RES="$DEST/Contents/Resources"
cp "$REPO/icon/ALBart.icns" "$RES/applet.icns"
/usr/libexec/PlistBuddy -c "Delete :CFBundleIconName" "$DEST/Contents/Info.plist" 2>/dev/null || true
rm -f "$RES/Assets.car"
codesign --force --deep -s - "$DEST" 2>/dev/null
touch "$DEST"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$DEST"
echo "Built $DEST (starts $REPO/start)"

if [[ $DOCK -eq 1 ]]; then
    URL="$(python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve().as_uri() + "/")' "$DEST")"
    if defaults read com.apple.dock persistent-apps 2>/dev/null | grep -qF "\"$URL\""; then
        echo "Already in the Dock."
    else
        defaults write com.apple.dock persistent-apps -array-add \
            "<dict><key>tile-data</key><dict><key>file-data</key><dict><key>_CFURLString</key><string>$URL</string><key>_CFURLStringType</key><integer>15</integer></dict></dict></dict>"
        killall Dock
        echo "Added to the Dock."
    fi
fi
