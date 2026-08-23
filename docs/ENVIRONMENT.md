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

There are no `DATABASE_URL`, auth-token, cloud-provider, LLM, or client-secret variables in the repository. No secret should be added to the committed manifests. Codex/FlyWire access, if required, is handled by the external browser/session used to download data; the runtime itself does not call a user account API.

## Client-visible versus server-only values

The browser receives the capability report and run telemetry, including dataset snapshot, backend labels, memory limits, neuron IDs for registered populations, body pose, stimulus values, and run-folder paths returned by the server. It does not receive compiler credentials or process environment variables. Because the server is local-only and unauthenticated, anyone who can connect to the loopback port can read that information and control the experiment.

`config/dataset_manifest.json`, `config/runtime_manifest.json`, and the circuit/registry files are build/runtime inputs, not secrets. Run manifests intentionally include hashes, source commits, calibration, and performance data for reproducibility.
