import sys
from pathlib import Path

from brian2 import NeuronGroup, ms, prefs, run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flybrain.toolchain import ensure_msvc_environment


compiler = ensure_msvc_environment()
if not compiler["cython_compile_verified"]:
    raise RuntimeError(f"MSVC/Windows SDK unavailable: {compiler}")
prefs.codegen.target = "cython"
group = NeuronGroup(
    1,
    "dv/dt=-v/(1*ms):1",
    threshold="v>0.5",
    reset="v=0",
    method="euler",
)
group.v = 1
run(0.1 * ms)
print("PASS: Brian2 Cython backend compiled and ran")
