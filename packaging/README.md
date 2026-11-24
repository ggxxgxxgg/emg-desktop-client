# 1.0.0 release boundary

`release-manifest.json` is the platform-neutral packaging contract. A release
must carry the Python 3.12 lockfile, the configuration template, and the
MediaPipe `hand_landmarker.task` asset. The selected adapter is determined at
startup and the client falls back to CPU inference when a GPU delegate cannot
be initialized.

The manifest records the hardware checks that remain outside the offline gate.
The S015 step is the only acceptance point for a real BLE wristband.
