# Environment and configuration

The application intentionally has very few application-specific environment variables. Most configuration is committed in JSON manifests or passed as PowerShell parameters so a run can record its exact inputs.

| Variable / input | Required | Used by | Purpose | Safe example |
| --- | --- | --- | --- | --- |
| `INCLUDE` | No | `src/flybrain/toolchain.py` | Semicolon-separated MSVC/Windows SDK include directories. Used to detect `io.h`; normally supplied by a Visual Studio developer shell. | `C:\BuildTools\VC\Tools\MSVC\...\include` |
| `ProgramFiles(x86)` | No | `toolchain.py` | Locates `vswhere.exe` for Visual Studio discovery. Falls back to `C:\Program Files (x86)`. | `C:\Program Files (x86)` |
| `COMSPEC` | No | `toolchain.py` | Shell used to execute `vcvars64.bat`; defaults to `cmd.exe`. | `C:\Windows\System32\cmd.exe` |
| `-DataRoot` PowerShell parameter | Yes for non-default data location | `bootstrap.ps1`, `setup-python.ps1` | Selects where inputs, source checkouts, manifests, and runs are stored. Must match `config/dataset_manifest.json:data_root`. | `E:\fruit-fly-data` |
| `-Port` PowerShell parameter | No | `start.ps1` | Loopback HTTP port for Uvicorn. | `8010` |
| `VenvPath` PowerShell parameter | No | `setup-python.ps1` | Overrides the virtual-environment directory. | `E:\venvs\flybrain` |
| `FLYBRAIN_PYTHON314` | No | `setup-python.ps1` | Explicit verified Python 3.14.6 executable. | `C:\Python314\python.exe` |
| `FLYBRAIN_PYTHON314_DEV_ROOT` | No | `setup-python.ps1` | Matching root containing `Include\Python.h` and `libs\python314.lib`. | `C:\Python314` |
| `FLYBRAIN_PYTHON312` | No | `setup_genn_venv.ps1` | Explicit Python 3.12 executable for PyGeNN. | `C:\Python312\python.exe` |
| `-WheelCache` PowerShell parameter | No | `setup-python.ps1` | Installs the lock without network access from a predownloaded wheel directory. | `D:\wheel-cache\py314` |
| `FLYBRAIN_KAGGLE_KERNEL` | No | Kaggle backend | Private kernel slug used for submit/status/download; defaults to this project's `yassinepg1/fafb-v783-exact-recurrence`. | `account/your-private-kernel` |
| `FLYBRAIN_PERSISTENT_RUNNER_URL` | For persistent jobs | Persistent client | HTTPS base URL of the provisioned GPU worker. | `https://gpu.example.org` |
| `FLYBRAIN_PERSISTENT_RUNNER_TOKEN` | For persistent jobs | Persistent client | Bearer token; never committed or logged. | `<secret>` |
| `FLYBRAIN_RUNNER_TOKEN` | On GPU host | Persistent service | Server-side bearer token. | `<same secret>` |
| `FLYBRAIN_RUNNER_JOBS` | No | Persistent service | Durable job volume. | `/var/lib/flybrain/jobs` |
| `FLYBRAIN_COMPLETE_CIRCUIT` | On GPU host | Persistent service | Read-only complete NPZ mount. | `/data/circuit_complete_v783.npz` |

There is no `DATABASE_URL`, cloud-provider, LLM, or committed client secret. Kaggle uses its external SDK credential store; persistent runner tokens are environment-only and redacted from durable errors. No secret should be added to a manifest or report.

## Client-visible versus server-only values

The browser receives the capability report and run telemetry, including dataset snapshot, backend labels, memory limits, neuron IDs for registered populations, body pose, stimulus values, and run-folder paths returned by the server. It does not receive compiler credentials or process environment variables. Because the server is local-only and unauthenticated, anyone who can connect to the loopback port can read that information and control the experiment.

`config/dataset_manifest.json`, `config/runtime_manifest.json`, and the circuit/registry files are build/runtime inputs, not secrets. Run manifests intentionally include hashes, source commits, calibration, and performance data for reproducibility.
