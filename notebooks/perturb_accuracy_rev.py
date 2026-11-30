"""30/11/26: per-class accuracy under frame reversal, full SSv2 val, any of the three backbones (MODEL=umt|vm|tf).
Rev = sampled frames in reverse order (= pixel_values.flip on the time axis, as in every ablation driver).
Rev1 (VM only) = the 2-frame tubelets in reverse order, frames inside each kept (the C1 analogue).
R is re-run as a pipeline check (written as _R_recheck; the R files on disk are never overwritten).
Outputs (model's existing stage1 folder), per condition in {Rev, Rev1, R_recheck}: per_class_accuracy_<tag>_<cond>.csv
and per_clip_logits_<tag>_<cond>.parquet (raw: clip_id, class_id, pred, correct, 174 fp16 logits).
Usage: MODEL=vm uv run python notebooks/perturb_accuracy_rev.py   (MAX_CLIPS=8 for a local smoke)"""
import os
import sys
from pathlib import Path
import av
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent))
from ToT_utils import CHECKPOINT_REGISTRY, DATASET_REGISTRY, MODEL_REGISTRY, get_frame_sampler, get_processor
from perturb_accuracy_vm_kinetics import save_csv
from perturb_accuracy_vm_ssv2 import load_ssv2_clips

_ssv2 = DATASET_REGISTRY["ssv2"]
MODELS = {"umt": ("umt", "stage1_class_selection_UMT_ssv2", "UMT_ssv2", ("R", "Rev")),
          "vm": ("videomae", "stage1_class_selection_VM_ssv2", "VM_ssv2", ("R", "Rev", "Rev1")),
          "tf": ("timesformer", "stage1_class_selection_TF", "TF", ("R", "Rev"))}
_m = MODELS[os.environ.get("MODEL", "vm")]
CFG = {"model_name": _m[0], "out_dir": ROOT / "outputs" / _m[1], "tag": _m[2], "conditions": _m[3],
       "labels_path": os.environ.get("LABELS_PATH", str(_ssv2["labels_path"])),
       "validation_path": os.environ.get("VALIDATION_PATH", str(_ssv2["validation_path"])),
       "video_dir": os.environ.get("VIDEO_DIR", str(_ssv2["video_dir"])),
       "max_clips": int(os.environ.get("MAX_CLIPS", 0)),          # 0 = full val; >0 = smoke, written to <dir>_smoke
       "batch_size": 8, "num_workers": 4, "device": "cuda" if torch.cuda.is_available() else "cpu"}
CFG["num_frames"] = MODEL_REGISTRY[CFG["model_name"]]["num_frames"]
CFG["frame_sampler"] = get_frame_sampler("ssv2", MODEL_REGISTRY[CFG["model_name"]])   # same as the R runs


def reorder(sampled, condition):
    """R as sampled; Rev = whole list reversed; Rev1 = 2-frame tubelets reversed, inside order kept."""
    if condition == "Rev":
        return sampled[::-1]
    if condition == "Rev1":
        pairs = [sampled[i:i + 2] for i in range(0, len(sampled), 2)]
        return [f for p in pairs[::-1] for f in p]
    return sampled


class RevDataset(Dataset):
    """Decode all native frames, sample with the model's own SSv2 sampler, then reorder the sampled frames."""
    def __init__(self, paths, labels, processor, cfg, condition):
        self.paths, self.labels, self.processor, self.cfg, self.condition = paths, labels, processor, cfg, condition

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with av.open(str(self.paths[idx])) as container:
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        idxs = self.cfg["frame_sampler"](len(frames), self.cfg["num_frames"])
        sampled = reorder([frames[i] for i in idxs], self.condition)
        return self.processor(sampled, return_tensors="pt")["pixel_values"].squeeze(0), self.labels[idx]


def run_condition(model, paths, labels, processor, cfg, condition):
    """All 174 logits for every clip under one condition (fp16), shape (n_clips, 174)."""
    loader = DataLoader(RevDataset(paths, labels, processor, cfg, condition), batch_size=cfg["batch_size"],
                        num_workers=cfg["num_workers"], pin_memory=True)
    out = []
    with torch.no_grad():
        for pv, _ in tqdm(loader, desc=f"Condition {condition}"):
            out.append(model(pixel_values=pv.to(cfg["device"])).logits.float().cpu().half())
    return torch.cat(out).numpy()


def save_clips(logits, clip_ids, labels, condition, path):
    """Raw per-clip record: clip_id, class_id, condition, pred, correct + lg_000..lg_173 (fp16)."""
    df = pd.DataFrame(logits, columns=[f"lg_{i:03d}" for i in range(logits.shape[1])])
    df.insert(0, "clip_id", clip_ids); df.insert(1, "class_id", labels); df.insert(2, "condition", condition)
    df.insert(3, "pred", logits.argmax(1)); df.insert(4, "correct", (df.pred == df.class_id).astype(int))
    df.to_parquet(path, index=False)


def main(cfg):
    ckpt = CHECKPOINT_REGISTRY[(cfg["model_name"], "ssv2")]
    processor = get_processor(MODEL_REGISTRY[cfg["model_name"]], ckpt)
    model = MODEL_REGISTRY[cfg["model_name"]]["model_class"].from_pretrained(ckpt).to(cfg["device"]).eval()
    paths, clip_ids, labels, id2label = load_ssv2_clips(cfg)
    out = cfg["out_dir"]
    if cfg["max_clips"]:                                  # smoke: never write into the real folder
        n = cfg["max_clips"]
        paths, clip_ids, labels, out = paths[:n], clip_ids[:n], labels[:n], out.with_name(out.name + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    for cond in cfg["conditions"]:
        logits = run_condition(model, paths, labels, processor, cfg, cond)
        name = "R_recheck" if cond == "R" else cond
        save_clips(logits, clip_ids, labels, cond, out / f"per_clip_logits_{cfg['tag']}_{name}.parquet")
        save_csv(logits.argmax(1).tolist(), labels, id2label, out / f"per_class_accuracy_{cfg['tag']}_{name}.csv")


if __name__ == "__main__":
    main(CFG)
