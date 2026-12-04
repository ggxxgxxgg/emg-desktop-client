"""PyInstaller entry point, shared by Windows and macOS."""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()

    from emg_client.platform_adapters.packaged_runtime import prepare_packaged_runtime

    prepare_packaged_runtime()

    from emg_client.__main__ import main

    raise SystemExit(main())
