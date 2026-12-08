"""T16: mede tempo e pico de RAM da inferência por manifesto, sem cache, 4 processos."""
import json
import resource
import subprocess
import sys
import tempfile
import time

import _common  # noqa: F401
from _common import ROOT

cfg = sys.argv[1] if len(sys.argv) > 1 else "configs/e3_reinhard_augment.yaml"
res = {}
for split in ("validation", "robustness"):
    with tempfile.TemporaryDirectory() as d:
        t = time.time()
        subprocess.run([sys.executable, "-c", f"""
import sys; sys.argv=['predict','{cfg}','--split','{split}','--out','{d}/p.csv']
sys.path.insert(0,'{ROOT}/scripts'); import _common
import pathoshift.pipeline as P; f=P.features_for
P.features_for=lambda *a, **k: f(*a, **{{**k,'cache_dir':'{d}/cache'}})
import runpy; runpy.run_path('{ROOT}/scripts/predict.py', run_name='__main__')
"""], check=True, capture_output=True)
        res[split] = {"seconds": round(time.time() - t, 1)}
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
res["peak_rss_mb_largest_child"] = round(ru.ru_maxrss / 1024, 1)
res["cpu"] = open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(" :\t")
res["threads"] = 4
(ROOT / "outputs/timings_inference.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
