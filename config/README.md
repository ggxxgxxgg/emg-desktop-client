# Configuration examples

`example.json` is a validated starting point for the 1.0.0 client. Copy it to
an application settings location or pass it with `--config`. The default uses
the 2000 Hz Mock source and synthetic camera frames, so it is safe for offline
development. Change `emg.source_kind` to `ble` and set
`emg.target_device_id` only after the S015 hardware acceptance step.

On Linux, set `emg.bluez_adapter` to an existing controller name such as `hci1`
to use a specific USB adapter for discovery, connection, and recovery. Omit it
or use `null` for backend selection. A non-null value requires Linux; it does
not change the system default controller or other devices' connections.
The acceptance CLI's `--scan-adapter hci1` also applies to `--suite product`
and is saved in `product-settings.json` for the normal four-process workbench.
Actions and UGREEN controllers use this same path; controller selection does
not imply that a particular host/adapter/peripheral combination has passed
hardware acceptance. For operator-run Linux product diagnostics, combine
`--hci-monitor --close-after-product` to capture startup through worker cleanup
without an unbounded upload/UI wait. This requires the existing `sudo -v`
authorization for `btmon` and never changes PHY, drivers, or controller defaults.

The `data_root_dir` value may contain spaces or non-ASCII characters. Model
assets are loaded through `model_asset_buffer`, so a configured model path does
not depend on an ASCII-only filesystem path.
