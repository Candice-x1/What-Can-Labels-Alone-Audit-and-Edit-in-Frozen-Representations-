"""CLIP ViT-B/32 image features."""
import os
import glob
import argparse

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

import open_clip


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


# Dataset objects

class PathDataset(Dataset):
    def __init__(self, records, preprocess):
        self.records = records
        self.preprocess = preprocess

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec["path"]).convert("RGB")
        x = self.preprocess(img)
        return x, int(rec["y"]), int(rec["e"]), rec["path"]


# Dataset parsing

def load_celeba_records(data_root):
    from torchvision.datasets import CelebA

    root_candidates = [
        os.path.join(data_root, "celeba"),
        os.path.join(data_root, "CelebA"),
    ]
    root = find_existing(root_candidates)
    if root is None:
        raise FileNotFoundError("Could not find CelebA root under data_root/celeba or data_root/CelebA")

    ds_train = CelebA(root=data_root, split="train", target_type="attr", download=False)
    ds_valid = CelebA(root=data_root, split="valid", target_type="attr", download=False)
    ds_test = CelebA(root=data_root, split="test", target_type="attr", download=False)

    attr_names = ds_train.attr_names
    if "Blond_Hair" not in attr_names or "Male" not in attr_names:
        raise RuntimeError("CelebA attrs Blond_Hair / Male not found.")

    y_idx = attr_names.index("Blond_Hair")
    e_idx = attr_names.index("Male")

    img_dir = find_existing([
        os.path.join(root, "img_align_celeba"),
        os.path.join(root, "celeba", "img_align_celeba"),
    ])
    if img_dir is None:
        raise FileNotFoundError("Could not find img_align_celeba directory.")

    def build(ds):
        recs = []
        for i in range(len(ds)):
            fn = ds.filename[i]
            attrs = ds.attr[i].numpy()
            y = int(attrs[y_idx])
            e = int(attrs[e_idx])
            path = os.path.join(img_dir, fn)
            recs.append({"path": path, "y": y, "e": e})
        return recs

    train_records = build(ds_train) + build(ds_valid)
    test_records = build(ds_test)

    return {"train": train_records, "test": test_records}


def load_waterbirds_records(data_root):
    root_candidates = [
        os.path.join(data_root, "waterbirds_v1.0"),
        os.path.join(data_root, "waterbirds"),
        os.path.join(data_root, "Waterbirds"),
    ]
    root = find_existing(root_candidates)
    if root is None:
        raise FileNotFoundError("Could not find Waterbirds root.")

    metadata_path = find_existing([
        os.path.join(root, "metadata.csv"),
        os.path.join(root, "waterbirds_v1.0", "metadata.csv"),
    ])
    if metadata_path is None:
        raise FileNotFoundError("Could not find Waterbirds metadata.csv")

    meta = pd.read_csv(metadata_path)

    img_col = None
    for c in ["img_filename", "filename", "path"]:
        if c in meta.columns:
            img_col = c
            break
    if img_col is None:
        raise RuntimeError("Waterbirds metadata must contain img_filename / filename / path")

    y_col = None
    for c in ["y", "label", "target"]:
        if c in meta.columns:
            y_col = c
            break
    if y_col is None:
        raise RuntimeError("Waterbirds metadata must contain y / label / target")

    e_col = None
    for c in ["place", "background", "env", "environment"]:
        if c in meta.columns:
            e_col = c
            break
    if e_col is None:
        raise RuntimeError("Waterbirds metadata must contain place / background / env / environment")

    split_col = None
    for c in ["split", "split_id"]:
        if c in meta.columns:
            split_col = c
            break
    if split_col is None:
        raise RuntimeError("Waterbirds metadata must contain split / split_id")

    def split_name(v):
        # common convention: 0 train, 1 val, 2 test
        return "train" if int(v) in [0, 1] else "test"

    base_dirs = [
        root,
        os.path.join(root, "images"),
        os.path.join(root, "waterbirds_v1.0"),
    ]

    out = {"train": [], "test": []}
    for _, row in meta.iterrows():
        rel = str(row[img_col])
        abspath = None
        for bd in base_dirs:
            p = os.path.join(bd, rel)
            if os.path.exists(p):
                abspath = p
                break
        if abspath is None:
            continue

        sname = split_name(row[split_col])
        out[sname].append({
            "path": abspath,
            "y": int(row[y_col]),
            "e": int(row[e_col]),
        })

    if len(out["train"]) == 0 or len(out["test"]) == 0:
        raise RuntimeError("Parsed Waterbirds train/test is empty.")

    return out


def load_pacs_records(data_root, seed=0):
    root_candidates = [
        os.path.join(data_root, "PACS"),
        os.path.join(data_root, "pacs"),
    ]
    root = find_existing(root_candidates)
    if root is None:
        raise FileNotFoundError("Could not find PACS root.")

    domains = []
    for d in sorted(os.listdir(root)):
        dpath = os.path.join(root, d)
        if os.path.isdir(dpath):
            domains.append(d)

    if len(domains) == 0:
        raise RuntimeError("No PACS domains found.")

    class_names = set()
    for dom in domains:
        dom_path = os.path.join(root, dom)
        for cls in sorted(os.listdir(dom_path)):
            cls_path = os.path.join(dom_path, cls)
            if os.path.isdir(cls_path):
                class_names.add(cls)

    class_names = sorted(list(class_names))
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    env_to_idx = {d: i for i, d in enumerate(domains)}

    rng = np.random.default_rng(seed)
    out = {"train": [], "test": []}

    for dom in domains:
        dom_path = os.path.join(root, dom)
        e = env_to_idx[dom]
        for cls in sorted(os.listdir(dom_path)):
            cls_path = os.path.join(dom_path, cls)
            if not os.path.isdir(cls_path):
                continue
            y = class_to_idx[cls]

            files = []
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
                files.extend(glob.glob(os.path.join(cls_path, ext)))
            files = sorted(files)
            if len(files) == 0:
                continue

            idx = np.arange(len(files))
            rng.shuffle(idx)
            cut = max(1, int(0.8 * len(files)))
            tr_idx = idx[:cut]
            te_idx = idx[cut:] if cut < len(files) else idx[-1:]

            for j in tr_idx:
                out["train"].append({"path": files[j], "y": y, "e": e})
            for j in te_idx:
                out["test"].append({"path": files[j], "y": y, "e": e})

    if len(out["train"]) == 0 or len(out["test"]) == 0:
        raise RuntimeError("Parsed PACS train/test is empty.")

    return out


def load_records_for_dataset(dataset_name, data_root, seed=0):
    dn = dataset_name.lower()
    if dn == "celeba":
        return load_celeba_records(data_root)
    elif dn == "waterbirds":
        return load_waterbirds_records(data_root)
    elif dn == "pacs":
        return load_pacs_records(data_root, seed=seed)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


# CLIP model

def build_clip_model(device, local_ckpt=""):
    model_name = "ViT-B-32"

    if local_ckpt is not None and str(local_ckpt).strip() != "":
        local_ckpt = str(local_ckpt).strip()
        if not os.path.isfile(local_ckpt):
            raise FileNotFoundError(f"CLIP weights not found: {local_ckpt}")
        pretrained_arg = local_ckpt
    else:
        pretrained_arg = "openai"

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained_arg
    )
    model = model.to(device)
    model.eval()
    return model, preprocess


@torch.no_grad()
def extract_features(records, model, preprocess, batch_size, num_workers, device):
    ds = PathDataset(records, preprocess)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    feats = []
    ys = []
    es = []
    paths = []

    for bi, (imgs, y, e, pths) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        z = model.encode_image(imgs)
        z = z / (z.norm(dim=-1, keepdim=True) + 1e-12)
        z = z.detach().cpu().numpy().astype(np.float32)

        feats.append(z)
        ys.append(y.numpy().astype(np.int64))
        es.append(e.numpy().astype(np.int64))
        paths.extend(list(pths))


    X = np.concatenate(feats, axis=0) if len(feats) > 0 else np.zeros((0, 512), dtype=np.float32)
    y = np.concatenate(ys, axis=0) if len(ys) > 0 else np.zeros((0,), dtype=np.int64)
    e = np.concatenate(es, axis=0) if len(es) > 0 else np.zeros((0,), dtype=np.int64)
    return X, y, e, np.array(paths, dtype=str)


# Main

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--weights",default="")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    set_seed(42)
    model,preprocess=build_clip_model(args.device,args.weights)
    cache=os.path.join(args.data,"feature_cache")
    os.makedirs(cache,exist_ok=True)
    for name in ("celeba","waterbirds","pacs"):
        records=load_records_for_dataset(name,args.data,seed=42)
        for split in ("train","test"):
            path=os.path.join(cache,f"{name}_{split}_clip_vit_b32_pt1.npz")
            if os.path.exists(path):
                raise FileExistsError(path)
            x,y,e,paths=extract_features(records[split],model,preprocess,128,0,args.device)
            np.savez_compressed(path,X=x,y=y,e=e,paths=paths)
            print(name,split,len(y))

if __name__=="__main__":
    main()
