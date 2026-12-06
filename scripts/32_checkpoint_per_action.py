import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from importlib import util
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import aoe2_sequences as seqs
spec = util.spec_from_file_location("p11", REPO / "scripts" / "11_predict.py")
p11 = util.module_from_spec(spec); spec.loader.exec_module(p11)
processed = REPO / "data" / "processed"
runs, sessions = seqs.prepare(processed)
ref = pd.read_parquet(processed / "predictions.parquet",
    columns=["session_id", "step", "true_action", "true_token", "tri_is_top1", "tri_is_top5", "tri_p_true"])
ckpts = [REPO/"models/transformer_v1/best.pt"] + [Path(c) for c in sorted(glob.glob(str(REPO/"models/transformer_v1/checkpoints/*.pt")))]
out = []
for path in ckpts:
    model, ck = p11.load_model(path, processed)
    windows = seqs.make_windows(sessions["test"], model.config.context, ck["train_config"]["stride"])
    f = p11.model_predictions(model, windows)
    m = f.merge(ref, on=["session_id", "step"], how="inner", validate="one_to_one")
    m["top1"] = m.true_rank.le(1); m["top5"] = m.true_rank.le(5)
    m["checkpoint"] = path.name; m["step_ckpt"] = int(ck["step"])
    out.append(m[["checkpoint", "step_ckpt", "true_action", "true_token", "top1", "top5", "p_true", "tri_is_top1", "tri_is_top5", "tri_p_true"]])
    print(path.name, len(m), flush=True)
pd.concat(out, ignore_index=True).to_parquet(REPO / "data" / "processed" / "checkpoint_per_action_rows.parquet", index=False)
print("done")
