# Configuration examples

`example.json` is a validated starting point for the 1.0.0 client. Copy it to
an application settings location or pass it with `--config`. The default uses
the 2000 Hz Mock source and synthetic camera frames, so it is safe for offline
development. Change `emg.source_kind` to `ble` and set
`emg.target_device_id` only after the S015 hardware acceptance step.

The `data_root_dir` value may contain spaces or non-ASCII characters. Model
assets are loaded through `model_asset_buffer`, so a configured model path does
not depend on an ASCII-only filesystem path.
