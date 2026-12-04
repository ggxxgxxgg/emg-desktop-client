#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    printf '%s\n' 'This build targets Apple Silicon. Run it with native arm64 Python on the Mac.'
    exit 1
fi

BUILD_PYTHON="${EMG_BUILD_PYTHON:-python3.12}"
"$BUILD_PYTHON" -c '
import platform, sys
assert sys.version_info[:2] == (3, 12), "Python 3.12 is required"
assert platform.machine() == "arm64", "Use native arm64 Python"
assert int(platform.mac_ver()[0].split(".")[0]) >= 13, "Dependencies require macOS 13 or newer"
'
for tool in codesign lipo ditto; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Required macOS build tool is missing: %s\n' "$tool" >&2
        exit 1
    fi
done

SOURCE_REVISION="unknown"
if [[ -e .git ]] && command -v git >/dev/null 2>&1; then
    SOURCE_REVISION="$(git rev-parse --verify HEAD)"
elif [[ -f SOURCE_COMMIT ]]; then
    SOURCE_REVISION="$(tr -d '\r\n' < SOURCE_COMMIT)"
fi
if [[ ! "$SOURCE_REVISION" =~ ^[0-9a-fA-F]{40}$ && ! "$SOURCE_REVISION" =~ ^[0-9a-fA-F]{64}$ ]]; then
    printf '%s\n' 'A Git checkout or a valid SOURCE_COMMIT file is required for build provenance.' >&2
    exit 1
fi
if [[ ! -f assets/hand_landmarker.task ]]; then
    printf '%s\n' 'Place the verified model at assets/hand_landmarker.task before building.' >&2
    exit 1
fi

LOG_DIR="$PWD/build/logs/macos-arm64-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$LOG_DIR" build/cache build/tmp
exec > >(tee "$LOG_DIR/build.log") 2>&1
trap 'printf "Build or validation failed. Candidate artifacts remain unverified. Logs: %s\n" "$LOG_DIR" >&2' ERR
export PIP_CACHE_DIR="$PWD/build/cache"
export TMPDIR="$PWD/build/tmp/"
export PYTHONUTF8=1

VENV_PYTHON="$PWD/.build-venv/bin/python"
if [[ ! -e .build-venv ]]; then
    "$BUILD_PYTHON" -m venv .build-venv
fi
"$VENV_PYTHON" -c '
import platform, sys
from pathlib import Path
assert sys.version_info[:2] == (3, 12) and platform.machine() == "arm64", "Incompatible .build-venv"
assert sys.prefix != sys.base_prefix, "Expected an isolated build environment"
config = (Path(sys.prefix) / "pyvenv.cfg").read_text().lower()
assert "include-system-site-packages = false" in config, "Build environment must isolate dependencies"
'
"$VENV_PYTHON" -m pip install --upgrade pip
"$VENV_PYTHON" -m pip install -c packaging/constraints-runtime.txt -e . -r packaging/requirements-native.txt
"$VENV_PYTHON" -m pip check
"$VENV_PYTHON" -m pip freeze > "$LOG_DIR/installed-packages.txt"

BUILD_ARGS=(--model assets/hand_landmarker.task --arch arm64 --source-commit "$SOURCE_REVISION")
if [[ -n "${EMG_CODESIGN_IDENTITY:-}" ]]; then
    BUILD_ARGS+=(--codesign-identity "$EMG_CODESIGN_IDENTITY")
fi
"$VENV_PYTHON" packaging/build_native.py "${BUILD_ARGS[@]}"

APP="$PWD/dist/native/EMGDesktop.app"
BINARY="$APP/Contents/MacOS/EMGDesktop"
lipo "$BINARY" -verify_arch arm64
codesign --verify --deep --strict --verbose=2 "$APP" > "$LOG_DIR/codesign-verify.log" 2>&1
codesign -dv --verbose=2 "$APP" > "$LOG_DIR/codesign-details.log" 2>&1
"$BINARY" --self-check > "$LOG_DIR/self-check.json" 2> "$LOG_DIR/self-check.stderr.log"
"$VENV_PYTHON" - "$APP" "$LOG_DIR/self-check.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

app, report_path = map(Path, sys.argv[1:])
report = json.loads(report_path.read_text(encoding="utf-8"))
assert report["passed"], report
assert any(check["name"] == "model_asset" and check["status"] == "ok"
           for check in report["checks"]), report
models = {path.resolve() for path in app.rglob("hand_landmarker.task")}
assert models, "The application bundle is missing the model"
for model in models:
    assert hashlib.sha256(model.read_bytes()).hexdigest() == (
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
    ), model
PY
QT_QPA_PLATFORM=offscreen "$BINARY" --headless-smoke > "$LOG_DIR/headless-smoke.log" 2>&1
"$BINARY" --list-cameras > "$LOG_DIR/cameras.json" 2> "$LOG_DIR/cameras.stderr.log"
"$VENV_PYTHON" - "$LOG_DIR" "$SOURCE_REVISION" <<'PY'
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

logs, commit = Path(sys.argv[1]), sys.argv[2]
build_info = json.loads(Path("dist/native/build-info.json").read_text())
archive = Path(f"dist/native/emg-desktop-client-{build_info['version']}-darwin-arm64.zip")
cameras = json.loads((logs / "cameras.json").read_text())
assert isinstance(cameras, list), cameras
result = {
    "source_commit": commit,
    "validated_utc": datetime.now(UTC).isoformat(),
    "architecture": "arm64",
    "archive": str(archive.resolve()),
    "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    "codesign_verification": "passed",
    "model_verification": "passed",
    "startup_self_check": "passed; inspect self-check.json for warnings",
    "headless_smoke": "passed",
    "camera_discovery": "passed",
    "camera_count": len(cameras),
    "hardware_acceptance": "pending",
    "notarization": "not performed",
    "logs": str(logs),
}
(logs / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
PY
printf '%s\n' 'Build and startup verification passed. Open dist/native/EMGDesktop.app.'
printf 'Validation logs: %s\n' "$LOG_DIR"
