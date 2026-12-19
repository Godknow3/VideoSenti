"""CPU-only end-to-end check, no downloaded data or cloud calls."""
import sys
from pathlib import Path
import tempfile
import json
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from smoke import generate
from tools.experiment import stage

if __name__ == '__main__':
    out=ROOT/'experiments'/'synthetic_only'
    if out.exists():
        import time
        out=out.with_name(f"synthetic_only_{time.time_ns()}")
    with tempfile.TemporaryDirectory() as tmp:
        data=Path(tmp)
        generate(data)
        stage(out,data,'audit','cpu')
        stage(out,data,'B','cpu',1)
        stage(out,data,'B','cpu',2)
        stage(out,data,'B_s4','cpu')
        stage(out,data,'B_test','cpu')
        assert [r['step'] for r in json.loads((out/'B/training_monitor.json').read_text())['history']] == [1,2]
        from tools.report import report
        report(out,data,synthetic=True)

