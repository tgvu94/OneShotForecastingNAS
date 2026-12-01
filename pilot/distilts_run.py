"""fmteacher: one run of the released DistilTS code with a seed (Survey/experiments/fmteacher-plan.md, step D2).

    cd $NAS_ROOT/DistilTS && DISTILTS_SEED=0 python $NAS_REPO/pilot/distilts_run.py <the arguments of the released run.py>

The released files stay as they are.  Two things differ from `python run.py`, both in memory only:
  1. run.py sets `fix_seed = 2025`; this runner reads the seed from DISTILTS_SEED (default 2025, the released value).
  2. exp/exp_basic.py imports every teacher wrapper, and two of them need uni2ts and chronos-forecasting.  This runner
     gives empty modules for models.Moirai and models.Chronos, so a run with the TimeMoE teacher needs neither package.
"""
import os
import sys
import types

seed = int(os.environ.get("DISTILTS_SEED", "2025"))
sys.path.insert(0, os.getcwd())
for name in ("models.Moirai", "models.Chronos"):
    sys.modules[name] = types.ModuleType(name)
source = open("run.py").read()
assert source.count("fix_seed = 2025") == 1, "run.py is not the released file"
source = source.replace("fix_seed = 2025", f"fix_seed = {seed}")
sys.argv[0] = "run.py"
print(f"distilts_run: seed {seed}", flush=True)
exec(compile(source, "run.py", "exec"), {"__name__": "__main__", "__file__": "run.py"})
