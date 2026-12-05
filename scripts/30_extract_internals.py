#!/usr/bin/env python3
"""Pull the model internals needed for phase II out of a trained checkpoint.

One row per *target step*, just like predictions.parquet: the hidden state (and
optionally the attention) of the position that is used to predict run `step` of
a session. The windowing is the one from 11_predict.py (context 128, stride is
read from the checkpoint), so every target is scored exactly once and the rows
line up 1:1 with the rows of predictions.parquet.

What lands in --out (default data/internals/):

  index.parquet   One row per target step of the chosen splits. Row i here is
                  row i of every array below. Columns: split, session_id, step,
                  match_id, minute, age, true_token, run_length (of the target
                  run), age_prev / minute_prev (state of the last run the model
                  has actually seen) and window_pos (position of the query
                  inside its window, i.e. how much history it had available).

  hidden.npz      layer_0 (embedding output, already including minute and run
                  length) up to layer_4 (output of block 4). Each array is
                  (n_rows, d_model), float16.

  attention.npz   layer_0 .. layer_3, each (n_rows_attention, n_heads, context),
                  float16, written only for --attention-splits (default test).
                  The last axis is *not* an absolute key position but "d steps
                  back from the query": d = 0 is the last input action,
                  d = window_pos is BOS / the start of the window. The rows are
                  the index rows of those splits in the same order, see the
                  attention_rows array stored alongside.

  embeddings.npz  Action embeddings of every checkpoint (input embedding and
                  output head): checkpoint (names), step, epoch, token_embedding
                  and head_weight, each (n_ckpt, n_actions, d_model).

Usage: python scripts/30_extract_internals.py [--checkpoint models/transformer_v1/best.pt]
           [--splits val test] [--attention-splits test] [--out data/internals]
"""
from __future__ import annotations

import argparse
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# The helper modules live next to this script, not on the usual import path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aoe2_sequences as seqs  # noqa: E402

# 11_predict starts with a digit, so a plain `import` is not possible. Going
# through import_module is worth it: reusing load_model from there means the
# checkpoint and the vocabulary are validated exactly like during prediction,
# instead of having a second, slowly diverging copy of that logic here.
predict = import_module("11_predict")

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "models/transformer_v1/best.pt",
                        help="the model whose internals are extracted")
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=ROOT / "models/transformer_v1/checkpoints",
                        help="all *.pt in here (plus --checkpoint) go into embeddings.npz")
    parser.add_argument("--splits", nargs="+", default=["val", "test"],
                        choices=("train", "val", "test"))
    # Attention is by far the largest output (heads x context per row), so by
    # default it is only kept for the split that the analysis actually uses.
    parser.add_argument("--attention-splits", nargs="+", default=["test"],
                        choices=("train", "val", "test"))
    parser.add_argument("--processed", type=Path, default=seqs.DEFAULT_PROCESSED)
    parser.add_argument("--out", type=Path, default=ROOT / "data/internals")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="windows per forward pass (attention is memory-heavy)")
    return parser.parse_args()


def by_distance(weights: np.ndarray, query_pos: np.ndarray) -> np.ndarray:
    """Re-index attention from absolute key position to "positions back from the query".

    weights   : (n, heads, context) attention of each query over the keys of its window
    query_pos : (n,) absolute position of the query inside its own window

    Returns an array of the same shape where [..., d] is the weight the query
    puts on the key at position query_pos - d. Anything before the start of the
    window gets 0.

    Why bother: absolute positions are not comparable across rows, because a
    query at position 5 and one at position 120 see a different amount of
    history. After this, column 0 always means "the action right before", which
    is what the aggregation downstream assumes.
    """
    n, heads, context = weights.shape

    # For every row: the absolute key index belonging to distance 0, 1, 2, ...
    distance = np.arange(context)
    key = query_pos[:, None] - distance[None, :]        # (n, context)
    valid = key >= 0                                     # False = before the window start

    # take_along_axis wants the index with the same ndim as the data, so the
    # (n, context) index is broadcast over the head axis. Negative keys are
    # clipped to 0 first (they would wrap around) and masked out afterwards.
    index = np.clip(key, 0, None)[:, None, :].repeat(heads, axis=1)
    gathered = np.take_along_axis(weights, index, axis=2)
    return np.where(valid[:, None, :], gathered, 0.0)


@torch.no_grad()
def extract(model, windows: seqs.Windows, with_attention: bool, batch_size: int) -> dict[str, np.ndarray]:
    """Run the model over all windows and keep the state of every scored position.

    Also returns p_true (probability the model assigns to the true token). That
    value is redundant, but it is the cheapest way to prove afterwards that the
    extracted rows really belong to the predictions in predictions.parquet.
    """
    session_ids, steps, window_pos = [], [], []
    p_true, hidden, attention = [], [], []

    for start in range(0, len(windows), batch_size):
        part = slice(start, start + batch_size)

        tokens = torch.as_tensor(windows.tokens[part])
        minutes = torch.as_tensor(windows.minutes[part])
        run_lengths = torch.as_tensor(windows.run_lengths[part])
        logits, internals = model(tokens, minutes, run_lengths, return_internals=True)

        # Because of the stride, a window usually contains positions that were
        # already scored by an earlier window. Those carry IGNORE_INDEX and are
        # dropped here, which is what guarantees "every target exactly once".
        targets = windows.targets[part]
        rows, cols = np.nonzero(targets != seqs.IGNORE_INDEX)   # rows = window, cols = position

        session_ids.append(windows.session_ids[part][rows])     # one session id per window
        steps.append(windows.steps[part][rows, cols])
        window_pos.append(cols)

        # Probability of the token that actually followed, per kept position.
        probs = logits.softmax(dim=-1).numpy()[rows, cols]      # (kept, vocab)
        p_true.append(probs[np.arange(len(rows)), targets[rows, cols]])

        # internals["hidden"] is one tensor per layer, (b, context, d_model).
        # Picking [rows, cols] gives the state of the predicting position.
        # Stacked result: (layers + 1, kept, d_model), float16 to keep the file
        # in a sane size range (the values are only used for distances/probes).
        per_layer_hidden = [h.numpy()[rows, cols] for h in internals["hidden"]]
        hidden.append(np.stack(per_layer_hidden).astype(np.float16))

        if with_attention:
            per_layer_attention = []
            for layer in internals["attention"]:
                # (b, heads, query, key) -> only the kept queries -> (kept, heads, key).
                # rows/cols are advanced indices separated by a slice, so numpy
                # puts the combined axis first, which is exactly what we want.
                kept = layer.numpy()[rows, :, cols, :]
                per_layer_attention.append(by_distance(kept, cols))
            attention.append(np.stack(per_layer_attention).astype(np.float16))

    # hidden/attention have the layer axis in front, so they are concatenated
    # along axis 1 (the row axis); everything else is a flat per-row vector.
    result = {
        "session_id": np.concatenate(session_ids),
        "step": np.concatenate(steps),
        "window_pos": np.concatenate(window_pos),
        "p_true": np.concatenate(p_true),
        "hidden": np.concatenate(hidden, axis=1),
    }
    if with_attention:
        result["attention"] = np.concatenate(attention, axis=1)
    return result


def sort_order(session_ids: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Row order sorted by (session_id, step), i.e. the order of predictions.parquet."""
    # lexsort sorts by the last key first, so session_id is the primary key.
    return np.lexsort((steps, session_ids))


def embeddings(paths: list[Path], processed: Path) -> dict[str, np.ndarray]:
    """Collect input embeddings and output head of every checkpoint.

    Used to see how the action representation moves during training, so the
    checkpoints are returned in training order rather than in file order.
    """
    names, steps, epochs, token_emb, head = [], [], [], [], []

    for path in paths:
        model, checkpoint = predict.load_model(path, processed)
        names.append(f"{path.parent.name}/{path.name}")
        steps.append(checkpoint["step"])
        epochs.append(checkpoint["epoch"])
        # The input ids are shifted by TOKEN_OFFSET (PAD and BOS come first),
        # so drop those leading rows and keep the action rows only. The head has
        # no such offset, its rows are the actions already.
        token_emb.append(model.token_embedding.weight.detach().numpy()[seqs.TOKEN_OFFSET:])
        head.append(model.head.weight.detach().numpy())

    # Stable sort by training step: best.pt is a copy of one of the checkpoints
    # and ends up next to the checkpoint with the same step instead of at the end.
    order = np.argsort(steps, kind="stable")

    def pick(values):
        return np.asarray(values)[order]

    return {
        "checkpoint": pick(names),
        "step": pick(steps),
        "epoch": pick(epochs),
        "token_embedding": pick(token_emb).astype(np.float32),
        "head_weight": pick(head).astype(np.float32),
    }


def main() -> None:
    args = parse_args()
    started = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    model, checkpoint = predict.load_model(args.checkpoint, args.processed)
    runs, sessions = seqs.prepare(args.processed)
    # The stride has to match the one used for the predictions, otherwise the
    # windows (and with them the scored positions) would not be the same.
    stride = checkpoint["train_config"]["stride"]

    index_parts, hidden_parts, attention_parts, attention_rows = [], [], [], []
    offset = 0   # how many rows the previous splits already contributed

    for split in args.splits:
        windows = seqs.make_windows(sessions[split], model.config.context, stride)
        data = extract(model, windows, split in args.attention_splits, args.batch_size)

        # Sort once per split and apply the same permutation to every array, so
        # index.parquet and the npz files stay aligned row by row.
        order = sort_order(data["session_id"], data["step"])
        frame = pd.DataFrame({
            "session_id": data["session_id"][order],
            "step": data["step"][order],
            "window_pos": data["window_pos"][order],
            "p_true": data["p_true"][order],
        })
        frame.insert(0, "split", split)
        index_parts.append(frame)
        hidden_parts.append(data["hidden"][:, order])

        if "attention" in data:
            attention_parts.append(data["attention"][:, order])
            # Which global index rows the attention rows correspond to. Needed
            # because attention usually covers only a subset of the splits.
            attention_rows.append(np.arange(offset, offset + len(frame)))

        offset += len(frame)

    index = pd.concat(index_parts, ignore_index=True)

    # Attach the labels from the runs table: age/minute of the target run plus
    # the state of the previous run.
    labels = runs[["session_id", "step", "match_id", "minute", "age", "token_id", "run_length"]].copy()

    # *_prev is what the model knows at the moment it predicts `step`: the last
    # run it has seen. At step 0 there is no previous run, the model only sees
    # BOS, which means Dark Age (age 1) and minute 0.
    previous = labels.groupby("session_id")[["age", "minute"]].shift(1)
    labels["age_prev"] = previous["age"].fillna(1).astype("int8")
    labels["minute_prev"] = previous["minute"].fillna(0).astype("int16")
    labels = labels.rename(columns={"token_id": "true_token"})

    n_rows = len(index)
    index = index.merge(labels, on=["session_id", "step"], how="left", validate="one_to_one")
    if len(index) != n_rows or index["age"].isna().any():
        raise ValueError("some extracted rows have no matching run")

    # --- sanity checks -----------------------------------------------------
    # 1) every run of the chosen splits was scored exactly once
    expected = runs[runs["split"].isin(args.splits)]
    if n_rows != len(expected):
        raise ValueError(f"{n_rows} extracted rows, but {len(expected)} runs in {args.splits}")

    # 2) the extracted positions reproduce the stored predictions. If windowing
    #    or stride ever drift apart, this is where it shows up, not three
    #    notebooks later.
    predictions_path = args.processed / "predictions.parquet"
    if "test" in args.splits and predictions_path.exists():
        reference = pd.read_parquet(predictions_path, columns=["session_id", "step", "p_true"])
        both = index[index["split"] == "test"].merge(reference, on=["session_id", "step"],
                                                     suffixes=("", "_ref"))
        diff = np.abs(both["p_true"] - both["p_true_ref"]).max()
        print(f"check: {len(both):,} test rows match predictions.parquet, max |p_true diff| = {diff:.1e}")
        if len(both) != (index["split"] == "test").sum() or diff > 1e-4:
            raise ValueError("extracted rows do not reproduce predictions.parquet")

    # --- write the outputs -------------------------------------------------
    hidden = np.concatenate(hidden_parts, axis=1)
    np.savez_compressed(args.out / "hidden.npz",
                        **{f"layer_{i}": h for i, h in enumerate(hidden)})

    if attention_parts:
        attention = np.concatenate(attention_parts, axis=1)
        # Each attention row is a distribution, so it has to sum to 1. In float16
        # it will not be exact; the printed min/max makes the rounding error
        # visible instead of hiding it.
        sums = attention.astype(np.float32).sum(axis=-1)
        print(f"check: attention rows sum to 1 (min {sums.min():.3f}, max {sums.max():.3f}, float16)")
        np.savez_compressed(args.out / "attention.npz",
                            attention_rows=np.concatenate(attention_rows),
                            **{f"layer_{i}": a for i, a in enumerate(attention)})

    # p_true was only needed for the check above, it stays out of the index.
    index.drop(columns="p_true").to_parquet(args.out / "index.parquet", index=False)

    paths = sorted(args.checkpoint_dir.glob("*.pt")) + [args.checkpoint]
    np.savez_compressed(args.out / "embeddings.npz", **embeddings(paths, args.processed))

    print(f"{args.out}: {n_rows:,} rows ({', '.join(args.splits)}), {hidden.shape[0]} hidden layers, "
          f"attention for {', '.join(args.attention_splits)}, embeddings of {len(paths)} checkpoints "
          f"({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()