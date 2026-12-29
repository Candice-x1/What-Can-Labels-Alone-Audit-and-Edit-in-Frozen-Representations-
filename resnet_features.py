"""ImageNet ResNet-18 features for CelebA, Waterbirds and PACS."""
import os, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import models,transforms
from torchvision.datasets import CelebA

class CelebAHiddenEnvDataset(Dataset):
    def __init__(self, root, split="train", download=False, transform=None,
                 y_attr="Blond_Hair", e_attr="Male"):
        self.root = root
        self.transform = transform

        self.ds = CelebA(
            root=root,
            split=split,
            target_type="attr",
            download=download
        )

        if hasattr(self.ds, "attr_names"):
            attr_names = list(self.ds.attr_names)
        else:
            attr_names = [
                "5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
                "Bald", "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair",
                "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby", "Double_Chin",
                "Eyeglasses", "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones",
                "Male", "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes", "No_Beard",
                "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline",
                "Rosy_Cheeks", "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair",
                "Wearing_Earrings", "Wearing_Hat", "Wearing_Lipstick",
                "Wearing_Necklace", "Wearing_Necktie", "Young"
            ]

        self.y_idx = attr_names.index(y_attr)
        self.e_idx = attr_names.index(e_attr)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, attr = self.ds[idx]
        if self.transform is not None:
            img = self.transform(img)
        y = int(attr[self.y_idx].item() > 0)
        e = int(attr[self.e_idx].item() > 0)
        return img, y, e, idx


class WaterbirdsDataset(Dataset):
    def __init__(self, root, split="train", transform=None):
        self.root = root
        self.transform = transform

        meta_path = os.path.join(root, "metadata.csv")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing {meta_path}")

        df = pd.read_csv(meta_path)
        split_map = {"train": 0, "val": 1, "test": 2}
        s = split_map[split]

        df = df[df["split"] == s].reset_index(drop=True)
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel_path = row["img_filename"]
        img_path = os.path.join(self.root, rel_path)
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        y = int(row["y"])
        e = int(row["place"])
        return img, y, e, idx


def _find_pacs_split_dir(root):
    candidates = [
        os.path.join(root, "splits"),
        os.path.join(root, "pacs_label"),
        os.path.join(root, "split"),
        root,
    ]
    for d in candidates:
        if not os.path.isdir(d):
            continue
        txts = [x for x in os.listdir(d) if x.endswith(".txt")]
        if len(txts) > 0:
            return d
    raise FileNotFoundError(
        "Could not find PACS split-file directory. Expected txt files under one of: "
        f"{candidates}"
    )


def _candidate_pacs_split_files(domain, split):
    if split == "train":
        return [
            f"{domain}_train_kfold.txt",
            f"{domain}_train.txt",
        ]
    elif split == "catalog":
        return [f"{domain}_test_kfold.txt", f"{domain}_test.txt"]
    elif split == "test":
        return [
            f"{domain}_crossval_kfold.txt",
            f"{domain}_crossval.txt",
        ]
    else:
        raise ValueError(f"Unknown split: {split}")


def _resolve_pacs_image_path(root, rel_path):
    rel_path = rel_path.strip().replace("\\", "/")
    candidates = [
        os.path.join(root, rel_path),
        os.path.join(root, "images", rel_path),
        os.path.join(root, "kfold", rel_path),
        os.path.join(root, "pacs_label", rel_path),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not resolve PACS image path for '{rel_path}' under '{root}'")


class PACSOfficialSplitDataset(Dataset):
    DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]

    def __init__(self, root, split="train", transform=None):
        self.root = root
        self.transform = transform
        self.split = split

        split_dir = _find_pacs_split_dir(root)
        rows = []

        for d_idx, domain in enumerate(self.DOMAINS):
            found = None
            for fn in _candidate_pacs_split_files(domain, split):
                p = os.path.join(split_dir, fn)
                if os.path.exists(p):
                    found = p
                    break
            if found is None:
                raise FileNotFoundError(
                    f"Could not find PACS split file for domain={domain}, split={split} "
                    f"in {split_dir}. Tried: {_candidate_pacs_split_files(domain, split)}"
                )

            with open(found, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    toks = line.split()
                    rel_path = toks[0]
                    label = None
                    if len(toks) >= 2:
                        try:
                            label = int(toks[1])
                        except Exception:
                            label = None

                    img_path = _resolve_pacs_image_path(root, rel_path)
                    class_name = rel_path.replace("\\", "/").split("/")[1] if "/" in rel_path else None

                    rows.append({
                        "img_path": img_path,
                        "rel_path": rel_path,
                        "domain_name": domain,
                        "env": d_idx,
                        "class_name": class_name,
                        "raw_label": label,
                    })

        all_have_labels = all(r["raw_label"] is not None for r in rows)
        if all_have_labels:
            raw_labels = sorted(list(set(r["raw_label"] for r in rows)))
            if min(raw_labels) == 1:
                label_map = {lab: lab - 1 for lab in raw_labels}
            else:
                label_map = {lab: i for i, lab in enumerate(raw_labels)}
            for r in rows:
                r["y"] = label_map[r["raw_label"]]
        else:
            class_names = sorted(list(set(r["class_name"] for r in rows)))
            cls_map = {c: i for i, c in enumerate(class_names)}
            for r in rows:
                r["y"] = cls_map[r["class_name"]]

        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = Image.open(row["img_path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        y = int(row["y"])
        e = int(row["env"])
        return img, y, e, idx


# ============================================================
# Backbone and feature extraction
# ============================================================

class Identity(nn.Module):
    def forward(self, x):
        return x


def build_resnet18_feature_extractor(pretrained=True, device="cpu"):
    if pretrained:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        tfm = weights.transforms()
    else:
        model = models.resnet18(weights=None)
        tfm = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    model.fc = Identity()
    model.eval()
    model.to(device)
    return model, tfm


@torch.no_grad()
def extract_features_for_dataset(ds, model, batch_size=128, num_workers=4, device="cpu"):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    feats = []
    ys = []
    es = []
    idxs = []

    for batch in loader:
        x, y, e, idx = batch
        x = x.to(device)
        f = model(x).detach().cpu().numpy()
        feats.append(f)
        ys.append(y.numpy())
        es.append(e.numpy())
        idxs.append(idx.numpy())

    X = np.concatenate(feats, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    e = np.concatenate(es, axis=0).astype(np.int64)
    idx = np.concatenate(idxs, axis=0).astype(np.int64)
    return X, y, e, idx


def main():
    p=argparse.ArgumentParser()
    p.add_argument('data_root', type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',default='celeba,waterbirds,pacs')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--workers',type=int,default=0)
    a=p.parse_args()
    dest=a.output/'feature_cache'
    dest.mkdir(exist_ok=True,parents=True)
    model,tf=build_resnet18_feature_extractor(True,a.device)
    for name in a.datasets.split(','):
        def choose(split):
            if name=='celeba':return CelebAHiddenEnvDataset(a.data_root,split,transform=tf)
            if name=='waterbirds':return WaterbirdsDataset(a.data_root/name,split,tf)
            if name=='pacs':return PACSOfficialSplitDataset(a.data_root/name,split,tf)
            raise ValueError(name)
        tr,te=choose('train'),choose('test')
        if name=='pacs':
            if (len(tr),len(te))!=(8977,1014) or {v['rel_path'] for v in tr.rows}&{v['rel_path'] for v in te.rows}:
                raise ValueError('PACS requires disjoint train and crossval lists')
        for k,ds in [('train',tr),('test',te)]:
            path=dest/f'{name}_{k}_resnet18_pt1.npz'
            if path.exists():raise FileExistsError(path)
            # Preserve the frozen encoder's batch order, then select only crossval rows.
            catalog = None
            if name == 'pacs' and k == 'test':
                split_dir = Path(_find_pacs_split_dir(a.data_root / name))
                if all(any((split_dir / file).is_file() for file in _candidate_pacs_split_files(d, 'catalog'))
                       for d in te.DOMAINS):
                    catalog = choose('catalog')
            if catalog is not None:
                index = {r['rel_path']: i for i, r in enumerate(catalog.rows)}
                if len(index) != len(catalog):
                    raise ValueError('PACS catalog paths must be unique')
                keep = [index[r['rel_path']] for r in te.rows]
                features, _, _, _ = extract_features_for_dataset(catalog,model,128,a.workers,a.device)
                x = features[keep]
                y = np.array([r['y'] for r in te.rows])
                e = np.array([r['env'] for r in te.rows])
                ix = np.arange(len(te))
            else:
                x,y,e,ix=extract_features_for_dataset(ds,model,128,a.workers,a.device)
            extra={'paths':[v['rel_path'] for v in ds.rows]} if name=='pacs' else {}
            np.savez_compressed(path,X=x,y=y,e=e,idx=ix,**extra)
            print(path,x.shape)
if __name__=='__main__':main()
