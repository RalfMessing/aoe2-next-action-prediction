"""Score every checkpoint on the test split with the repo's own windowing (read-only use of the repo)."""
import sys, glob, time
from pathlib import Path
import numpy as np, pandas as pd, torch
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import aoe2_sequences as seqs
from aoe2_model import ModelConfig, NextActionTransformer
from importlib import util
spec = util.spec_from_file_location("p11", REPO / "scripts" / "11_predict.py")
p11 = util.module_from_spec(spec); spec.loader.exec_module(p11)

processed = REPO / "data" / "processed"
runs, sessions = seqs.prepare(processed)
ref = pd.read_parquet(processed / "predictions.parquet", columns=["session_id", "step", "is_top1", "is_top5", "p_true", "tri_is_top1", "tri_is_top5", "tri_p_true"])
ckpts = sorted(glob.glob(str(REPO / "models/transformer_v1/checkpoints/*.pt")))
ckpts = [REPO / "models/transformer_v1/best.pt"] + [Path(c) for c in ckpts]
rows = []
for path in ckpts:
    t = time.time()
    model, ck = p11.load_model(path, processed)
    windows = seqs.make_windows(sessions["test"], model.config.context, ck["train_config"]["stride"])
    f = p11.model_predictions(model, windows)
    rows.append(dict(checkpoint=path.name, step=int(ck["step"]), epoch=int(ck.get("epoch", -1)),
                     n=len(f), top1=f.true_rank.le(1).mean(), top5=f.true_rank.le(5).mean(),
                     p_true=f.p_true.mean(), seconds=round(time.time() - t, 1)))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(REPO / "reports" / "checkpoint_curve.csv", index=False)
# sanity: final best.pt must reproduce the stored predictions
best = pd.DataFrame(rows).iloc[0]
print("stored predictions: top1", ref.is_top1.mean(), "top5", ref.is_top5.mean(), "p_true", ref.p_true.mean(),
      "| trigram top1", ref.tri_is_top1.mean(), "top5", ref.tri_is_top5.mean())
