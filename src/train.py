"""Train one detector and keep the epoch with the lowest validation EER.

python -m src.train --config configs/cnn.yaml
python -m src.train --config configs/xlsr.yaml --set lr=3e-5 seed=1 --out results/runs/xlsr_lr3e-5_s1
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from .audio import fit_length, level, phone
from .metrics import eer
from .models import build


class Clips(torch.utils.data.Dataset):
    def __init__(self, root, df, train, phone_p, seed):
        self.audio = np.memmap(f"{root}/audio.i16", dtype=np.int16, mode="r")
        self.rows = df[["start", "n", "y"]].to_numpy()
        self.train, self.phone_p, self.seed, self.epoch = train, phone_p, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        start, n, y = self.rows[i]
        w = self.audio[start : start + n].astype(np.float32) / 32767
        rng = np.random.default_rng([self.seed, self.epoch, i]) if self.train else None   # new augmentation every epoch
        w = fit_length(w, rng=rng)
        if self.train and rng.random() < self.phone_p:
            w = level(phone(w, rng))
        return torch.from_numpy(np.ascontiguousarray(w)), torch.tensor(float(y))


@torch.no_grad()
def score(model, root, df, dev, batch=64):
    model.eval()
    out = []
    for x, _ in torch.utils.data.DataLoader(Clips(root, df, False, 0, 0), batch_size=batch, num_workers=2):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            out.append(model(x.to(dev)).float().cpu().numpy())
    return np.concatenate(out)                                    # log-odds, not probabilities


def train(cfg, root, out, test=True, dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    d = pd.read_csv(f"{root}/index.csv")
    en = d[d.lang == "en"]
    tr, va = en[en.split == "train"], en[en.split == "val"]
    if cfg["train_on"] == "clean":                                # the phone copy is then simulated on the fly
        tr = tr[tr.cond == "clean"]
    model = build(cfg["model"], cfg["dropout"]).to(dev)
    enc = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    groups = [{"params": rest, "lr": cfg.get("head_lr", cfg["lr"])}] + ([{"params": enc, "lr": cfg["lr"]}] if enc else [])
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"]) if enc else torch.optim.Adam(groups, weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    data = Clips(root, tr, True, cfg["phone_p"], cfg["seed"])
    best, state, log = 9.0, None, []
    for ep in range(cfg["epochs"]):
        data.epoch = ep
        g = torch.Generator().manual_seed(cfg["seed"] * 1000 + ep)
        model.train()
        for x, y in torch.utils.data.DataLoader(data, batch_size=cfg["batch"], shuffle=True, num_workers=2, generator=g):
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(x.to(dev)).float(), y.to(dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        v = eer(va.y, score(model, root, va, dev)); log.append(round(v, 4)); print(f"epoch {ep}: val EER {v:.3f}", flush=True)
        if v < best:
            best, state = v, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    os.makedirs(out, exist_ok=True)
    if test:
        t = d[d.split == "test"].copy()
        t["score"] = score(model, root, t, dev)
        t[["lang", "speaker", "generator", "y", "cond", "score"]].to_csv(f"{out}/test_scores.csv", index=False)
        torch.save(state, f"{out}/model.pt")
    json.dump({"config": cfg, "val_eer": best, "val_eer_per_epoch": log}, open(f"{out}/run.json", "w"), indent=1)   # written last
    return best


def load_config(path, overrides=()):
    cfg = yaml.safe_load(open(path))
    for kv in overrides:
        k, v = kv.split("=")
        assert k in cfg, f"unknown setting {k}"
        cfg[k] = type(cfg[k])(float(v)) if isinstance(cfg[k], (int, float)) else v
    return cfg


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config", required=True)
    a.add_argument("--set", nargs="*", default=[])
    a.add_argument("--data", default="data/processed")
    a.add_argument("--out", default="results/runs/run")
    a.add_argument("--no-test", action="store_true", help="use while choosing hyperparameters")
    a = a.parse_args()
    print("best val EER:", train(load_config(a.config, a.set), a.data, a.out, not a.no_test))


if __name__ == "__main__":
    main()
