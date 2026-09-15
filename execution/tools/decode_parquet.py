#!/usr/bin/env python3
"""Decode GSC v2 parquet (ogg/opus 48kHz) -> 16kHz int16 PCM shards (<=90MB each).

Shards are written sequentially to be friendly to size-capped FUSE mounts.
Index JSON records split, row order (identical to parquet), and shard layout.

Usage: python3 decode_parquet.py <split> <parquet_path> <out_dir>
Produces: <out_dir>/<split>_pcm_shard_XXX.npy (raw int16 via np.save) + <split>_index.json
"""
import io
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torchaudio

TARGET_SR = 16000
BYTES_PER_ROW = TARGET_SR * 2  # int16
ROWS_PER_SHARD = (90 * 1024 * 1024) // BYTES_PER_ROW  # ~2949


def decode_split(split, parquet_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pq.read_table(parquet_path).to_pandas()
    n = len(df)
    resampler = None
    shards = []
    buf = np.zeros((ROWS_PER_SHARD, TARGET_SR), dtype=np.int16)
    bi = 0
    shard_id = 0
    t0 = time.time()
    skip_rows = 0  # resume: rows covered by already-persisted shards
    i = -1
    for i, row in enumerate(df.itertuples()):
        if i < skip_rows:
            continue
        name = f"{split}_pcm_shard_{shard_id:03d}.npy"
        target = os.path.join(out_dir, name)
        if os.path.exists(target):  # resume: shard already persisted
            rows_here = min(ROWS_PER_SHARD, n - i)
            min_bytes = rows_here * BYTES_PER_ROW  # npy header adds a little
            if os.path.getsize(target) >= min_bytes:
                shards.append({"file": name, "start_row": i, "n_rows": int(rows_here)})
                skip_rows = i + rows_here
                shard_id += 1
                continue
            os.remove(target)  # truncated by an aborted copy; redo this shard
        raw = row.opus["bytes"] if isinstance(row.opus, dict) else row.opus[0]
        wav, sr = torchaudio.load(io.BytesIO(raw), format="ogg")
        if sr != TARGET_SR:
            if resampler is None or resampler.orig_freq != sr:
                resampler = torchaudio.transforms.Resample(sr, TARGET_SR)
            wav = resampler(wav)
        wav = wav[0, :TARGET_SR]
        if wav.numel() < TARGET_SR:
            wav = torch.nn.functional.pad(wav, (0, TARGET_SR - wav.numel()))
        buf[bi] = (wav.clamp(-1, 1) * 32767).to(torch.int16).numpy()
        bi += 1
        if bi == ROWS_PER_SHARD or i == n - 1:
            np.save(target, buf[:bi])
            shards.append({"file": name, "start_row": i - bi + 1, "n_rows": int(bi)})
            shard_id += 1
            bi = 0
        if (i + 1) % 2000 == 0:
            el = time.time() - t0
            print(f"[{split}] {i+1}/{n}  {el:.0f}s  ({(i+1)/el:.0f}/s)", flush=True)
    idx = {"split": split, "n_rows": n, "sample_rate": TARGET_SR,
           "dtype": "int16", "order": "parquet row order", "shards": shards}
    with open(os.path.join(out_dir, f"{split}_index.json"), "w") as f:
        json.dump(idx, f, indent=2)
    print(f"[{split}] DONE {n} rows in {time.time()-t0:.0f}s -> {len(shards)} shards", flush=True)


if __name__ == "__main__":
    decode_split(sys.argv[1], sys.argv[2], sys.argv[3])
