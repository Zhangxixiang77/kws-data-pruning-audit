"""ESC-50 dataset for the A5 transfer experiment.

Source: official ESC-50 master.zip (645,694,304 B) via OmniData/ESC-50
ModelScope mirror. Layout after extraction: ESC-50-master/audio/<clip>.wav,
ESC-50-master/meta/esc50.csv (columns: filename,fold,target,category,...).

Protocol: fold 5 = test, folds 1-4 = train (single-split variant of the
official 5-fold protocol; documented as such). 5 s clips @ 44.1 kHz,
resampled to 16 kHz, log-mel 40 x 501. frac subsampling is stratified-per-
class and seeded; manifest override works like the GSC dataset.
"""
import csv
import os
import random
import torch
import torchaudio
from torch.utils.data import Dataset

SAMPLE_RATE = 16000
CLIP_SEC = 5
N_MELS = 40
N_FFT = 400
HOP = 160


class ESC50(Dataset):
    def __init__(self, root, subset="training", frac=1.0, seed=0, manifest=None):
        """root: dir containing ESC-50-master/. subset in {training, testing}.
        manifest: JSON {"keep": ["FOLD/NAME.wav" or "NAME.wav", ...]} — training
        set becomes exactly those clips."""
        audio = os.path.join(root, "ESC-50-master", "audio")
        meta = os.path.join(root, "ESC-50-master", "meta", "esc50.csv")
        items = []
        with open(meta) as f:
            for row in csv.DictReader(f):
                fold = int(row["fold"])
                if subset == "training" and fold == 5:
                    continue
                if subset == "testing" and fold != 5:
                    continue
                items.append((os.path.join(audio, row["filename"]),
                              int(row["target"]), row["filename"]))

        rng = random.Random((seed * 7919 + sum(ord(c) for c in subset)) % (2**31))
        if manifest is not None:
            import json as _json
            with open(manifest) as mf:
                keep = set(_json.load(mf)["keep"])
            keep = {os.path.basename(k) for k in keep}
            kept = [(p, y, n) for p, y, n in items if n in keep]
            if not kept:
                raise ValueError(f"manifest {manifest} matched 0 clips")
        else:
            by_class = {}
            for it in items:
                by_class.setdefault(it[1], []).append(it)
            kept = []
            for y, lst in sorted(by_class.items()):
                lst = list(lst)
                rng.shuffle(lst)
                if frac < 1.0:
                    lst = lst[:max(1, int(len(lst) * frac))]
                kept.extend(lst)
        rng.shuffle(kept)
        self.items = [(p, y) for p, y, _ in kept]
        self.names = [n for _, _, n in kept]

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP,
            n_mels=N_MELS, power=2.0)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, y = self.items[idx]
        wav, sr = torchaudio.load(path)
        wav = wav.mean(0, keepdim=True)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        n = SAMPLE_RATE * CLIP_SEC
        wav = wav[:, :n]
        if wav.shape[1] < n:
            wav = torch.nn.functional.pad(wav, (0, n - wav.shape[1]))
        m = self.mel(wav).squeeze(0)
        x = torch.log(m + 1e-9)
        x = (x - x.mean()) / (x.std() + 1e-6)
        return x, y
