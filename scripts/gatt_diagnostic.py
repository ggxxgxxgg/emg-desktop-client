"""Manual S015 diagnostic entry; default Mock, --check never opens BLE or HCI."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emg_client.acceptance.gatt_diagnostic import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
