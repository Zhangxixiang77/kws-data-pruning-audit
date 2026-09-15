"""GSC v2 dataset pipeline for the 12-class keyword spotting task.

Data source: canonical Speech Commands v0.02 release (speech_commands_v0.02.tar.gz,
2,428,923,189 bytes — byte-official tensorflow.org artifact, fetched via the
OmniData/Speech_Commands mirror on ModelScope; sha/布局核对一致).

Layout after extraction: <root>/<word>/*.wav, <root>/_background_noise_/*.wav,
official validation_list.txt / testing_list.txt.

Task definition (Warden 2018; BC-ResNet protocol):
  - 10 command words: yes, no, up, down, left, right, on, off, stop, go
  - "silence": 1 s segments sampled from _background_noise_ clips (seeded, per split)
  - "unknown": the remaining 25 words
"""
import hashlib
import os
import random
import torch
import torchaudio
from torch.utils.data import Dataset

COMMANDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
LABELS = COMMANDS + ["silence", "unknown"]
SAMPLE_RATE = 16000
N_MELS = 40
N_FFT = 400
HOP = 160  # 10 ms -> 101 frames for 1 s audio


def _read_list(root, name):
    with open(os.path.join(root, name)) as f:
        return set(l.strip() for l in f if l.strip())


class SpeechCommands12(Dataset):
    """12-class GSC v2 with log-mel features. subset in {training, validation, testing}.

    frac / max_per_class subsampling is stratified-per-class and seeded, so pruning
    experiments always compare like-for-like class balance.
    Silence items are virtual ("NOISE::<i>"): 1 s crops of _background_noise_ clips,
    deterministic per (seed, subset, index). Default count = #command-items // 10,
    i.e. silence is ~1/11 of the set, matching common KWS protocol.
    """

    def __init__(self, root, subset="training", frac=1.0, seed=0, max_per_class=None,
                 n_silence=None, manifest=None, label_noise=0.0):
        """manifest: optional JSON file with {"keep": ["word/file.wav", ...]} — an
        agent-produced selection. When given, the training set is EXACTLY those
        files (frac/max_per_class ignored). Only valid for subset=training."""
        val_list = _read_list(root, "validation_list.txt")
        test_list = _read_list(root, "testing_list.txt")

        items = []
        for word in sorted(os.listdir(root)):
            wdir = os.path.join(root, word)
            if not os.path.isdir(wdir) or word == "_background_noise_":
                continue
            label = word if word in COMMANDS else "unknown"
            for f in sorted(os.listdir(wdir)):
                if not f.endswith(".wav"):
                    continue
                rel = f"{word}/{f}"
                in_val, in_test = rel in val_list, rel in test_list
                if subset == "training" and not in_val and not in_test:
                    items.append((os.path.join(wdir, f), LABELS.index(label)))
                elif subset == "validation" and in_val:
                    items.append((os.path.join(wdir, f), LABELS.index(label)))
                elif subset == "testing" and in_test:
                    items.append((os.path.join(wdir, f), LABELS.index(label)))

        # stratified, seeded subsample — or agent manifest override
        subset_id = sum(ord(c) for c in subset)  # stable across processes
        rng = random.Random((seed * 7919 + subset_id) % (2**31))
        if manifest is not None:
            import json as _json
            with open(manifest) as mf:
                keep = set(_json.load(mf)["keep"])
            kept = [(p, y) for p, y in items
                    if os.path.join(os.path.basename(os.path.dirname(p)), os.path.basename(p)) in keep]
            if not kept:
                raise ValueError(f"manifest {manifest} matched 0 training files")
        else:
            by_class = {}
            for it in items:
                by_class.setdefault(it[1], []).append(it)
            kept = []
            for y, lst in sorted(by_class.items()):
                lst = list(lst)
                rng.shuffle(lst)
                if max_per_class is not None:
                    lst = lst[:max_per_class]
                if frac < 1.0:
                    lst = lst[:max(1, int(len(lst) * frac))]
                kept.extend(lst)
        rng.shuffle(kept)
        self.items = kept

        # Symmetric label noise, training split only. Keyed per FILE PATH so the
        # same clip gets the same (possibly flipped) label in probe training,
        # scoring, and any selection-manifest run; nested across rates: the 10%
        # flipped set is a subset of the 20% set. Virtual silence stays clean.
        self.label_noise = label_noise
        if label_noise > 0 and subset == "training":
            noisy = []
            for p, y in self.items:
                h = int(hashlib.md5(p.encode()).hexdigest()[:8], 16)
                frng = random.Random(h)
                if frng.random() < label_noise:
                    y = frng.choice([c for c in range(len(LABELS)) if c != y])
                noisy.append((p, y))
            self.items = noisy

        noise_dir = os.path.join(root, "_background_noise_")
        self.noise_files = [os.path.join(noise_dir, f) for f in sorted(os.listdir(noise_dir))
                            if f.endswith(".wav")] if os.path.isdir(noise_dir) else []
        if n_silence is None:
            n_cmd = sum(1 for _, y in self.items if LABELS[y] in COMMANDS)
            n_silence = max(1, n_cmd // 10) if self.noise_files else 0
        self.n_silence = n_silence
        self.sil_label = LABELS.index("silence")
        self._n_real = len(self.items)
        self._sil_seed = (seed * 7919 + subset_id + 1) % (2**31)

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP,
            n_mels=N_MELS, power=2.0)

    def _features(self, wav):
        wav = wav[:, :SAMPLE_RATE]
        if wav.shape[1] < SAMPLE_RATE:
            wav = torch.nn.functional.pad(wav, (0, SAMPLE_RATE - wav.shape[1]))
        m = self.mel(wav).squeeze(0)
        return torch.log(m + 1e-9)

    def __len__(self):
        return self._n_real + self.n_silence

    def __getitem__(self, idx):
        if idx < self._n_real:
            path, y = self.items[idx]
            wav, sr = torchaudio.load(path)
        else:
            rng = random.Random(self._sil_seed + idx)  # deterministic silence crop
            f = rng.choice(self.noise_files)
            wav, sr = torchaudio.load(f)
            start = rng.randint(0, max(0, wav.shape[1] - SAMPLE_RATE))
            wav = wav[:, start:start + SAMPLE_RATE]
            y = self.sil_label
        x = self._features(wav)
        x = (x - x.mean()) / (x.std() + 1e-6)
        return x, y


def class_counts(ds):
    cnt = {}
    for _, y in ds.items:
        cnt[LABELS[y]] = cnt.get(LABELS[y], 0) + 1
    if ds.n_silence:
        cnt["silence"] = ds.n_silence
    return cnt
