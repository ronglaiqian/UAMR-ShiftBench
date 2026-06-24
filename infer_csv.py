"""Run SCP-TriCA inference on CSV manifests."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import matplotlib
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from scp_trica_model import Stage2SelectiveGateClassifier


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


CLASS_NAMES = ["2FSK", "4FSK", "BPSK", "QPSK", "OFDM", "CW", "LFM"]
DEFAULT_CSV_NAMES = {
    "D1": "labels_D1_test.csv",
    "D1_train": "labels_D1_train.csv",
    "D1_val": "labels_D1_val.csv",
    "D1_test": "labels_D1_test.csv",
    "D2": "labels_D2.csv",
    "D3": "labels_D3.csv",
    "D4": "labels_D4.csv",
    "D5": "labels_D5.csv",
    "D6": "labels_D6.csv",
}
BALANCED_SNR_DATASETS = {"D3", "D4"}
BALANCED_SNR_RANGES = (
    ("neg8_0", -8.0, 0.0, True, False),
    ("0_20", 0.0, 20.0, True, True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SCP-TriCA CSV inference.")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("model") / "scp_trica_best.pt")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Directory containing public CSV manifests.")
    parser.add_argument("--csv", nargs="*", default=None, help="CSV paths, or NAME=path pairs such as D1=labels.csv.")
    parser.add_argument("--datasets", nargs="+", default=["D1", "D2", "D3", "D4"])
    parser.add_argument("--output-dir", type=Path, default=Path("scp_trica_outputs"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--cyc-index",
        type=int,
        default=3,
        help="Legacy feat5 index used only when CSV has feat_mat but no cyc_path.",
    )
    parser.add_argument("--path-root", type=Path, default=None, help="Optional root for relative feature paths in CSV.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def read_checkpoint(path: Path) -> Dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {key[7:] if key.startswith("module.") else key: value for key, value in state_dict.items()}


def normalize_cfg(cfg: Optional[Dict]) -> Dict:
    out = dict(cfg or {})
    out.setdefault("num_classes", len(CLASS_NAMES))
    out.setdefault("p2p4_dim", 192)
    out.setdefault("p2p4_tokens", 64)
    out.setdefault("stft_token_hw", (8, 8))
    out.setdefault("cyc_token_hw", (8, 8))
    out.setdefault("cross_heads_2d", 4)
    out.setdefault("cross_heads_1d", 4)
    out.setdefault("dropout", 0.3)
    out.setdefault("gate_dropout", 0.0)
    out["stft_token_hw"] = tuple(out["stft_token_hw"])
    out["cyc_token_hw"] = tuple(out["cyc_token_hw"])
    return out


def load_model(checkpoint: Path, device: str) -> nn.Module:
    ckpt = read_checkpoint(checkpoint)
    state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    cfg = normalize_cfg(ckpt.get("model_cfg") if isinstance(ckpt, dict) else None)
    model = Stage2SelectiveGateClassifier(**cfg)
    model.load_state_dict(strip_module_prefix(state_dict), strict=True)
    model.to(device)
    model.eval()
    return model


def clean_path(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip().strip('"').strip("'")
    if text.lower() == "nan":
        return ""
    return os.path.normpath(text)


def resolve_path(value: object, csv_dir: Path, path_root: Optional[Path]) -> str:
    text = clean_path(value)
    if not text:
        return ""
    path = Path(text)
    if path.is_file():
        return str(path)
    if not path.is_absolute():
        if path_root is not None and (path_root / path).is_file():
            return str(path_root / path)
        if (csv_dir / path).is_file():
            return str(csv_dir / path)
    return str(path)


def load_mat_any(path: str) -> Dict[str, np.ndarray]:
    try:
        return sio.loadmat(path)
    except Exception:
        out = {}
        with h5py.File(path, "r") as file:
            for key in file.keys():
                out[key] = np.array(file[key])
        return out


def normalize_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).squeeze()
    if x.shape != (224, 224):
        raise ValueError(f"Expected 224x224 image, got {x.shape}")
    xmin, xmax = float(np.min(x)), float(np.max(x))
    if xmax > xmin and (xmax > 1.0 or xmin < 0.0):
        x = (x - xmin) / (xmax - xmin + 1e-12)
    elif xmax <= xmin:
        x = np.zeros_like(x, dtype=np.float32)
    return x.astype(np.float32)


def normalize_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).squeeze()
    if x.ndim != 1:
        raise ValueError(f"Expected 1D vector, got {x.shape}")
    return x.astype(np.float32)


def load_224_image(path: str) -> np.ndarray:
    ext = Path(path).suffix.lower()
    if ext == ".npy":
        x = np.asarray(np.load(path, allow_pickle=True)).squeeze()
        if x.ndim == 3 and x.shape[0] == 1:
            x = x[0]
        if x.ndim == 3 and x.shape[-1] == 1:
            x = x[..., 0]
        return normalize_2d(x)
    if ext == ".mat":
        mat = load_mat_any(path)
        for key in ["stft_224", "feat_stft", "stft", "img", "data"]:
            if key in mat:
                x = np.asarray(mat[key]).squeeze()
                if x.shape == (224, 224):
                    return normalize_2d(x)
        candidates = [np.asarray(mat[key]).squeeze() for key in mat if not key.startswith("__")]
        candidates = [x for x in candidates if x.shape == (224, 224)]
        if len(candidates) == 1:
            return normalize_2d(candidates[0])
    raise ValueError(f"Cannot load 224x224 image from {path}")


def load_1024_vector(path: str, preferred_keys: Sequence[str]) -> np.ndarray:
    ext = Path(path).suffix.lower()
    if ext == ".npy":
        x = np.asarray(np.load(path, allow_pickle=True)).squeeze()
        if x.shape == (1024,):
            return normalize_1d(x)
        if x.shape in [(1, 1024), (1024, 1)]:
            return normalize_1d(x.reshape(-1))
    if ext == ".mat":
        mat = load_mat_any(path)
        for key in preferred_keys:
            if key in mat:
                x = np.asarray(mat[key]).squeeze()
                if x.shape == (1024,) or x.shape in [(1, 1024), (1024, 1)]:
                    return normalize_1d(x.reshape(-1))
        candidates = []
        for key in mat:
            if key.startswith("__"):
                continue
            x = np.asarray(mat[key]).squeeze()
            if x.shape == (1024,) or x.shape in [(1, 1024), (1024, 1)]:
                candidates.append(x.reshape(-1))
        if len(candidates) == 1:
            return normalize_1d(candidates[0])
    raise ValueError(f"Cannot load 1024-vector from {path}")


def load_cyc_from_feat_mat(path: str, cyc_index: int) -> np.ndarray:
    mat = load_mat_any(path)
    if "feat5" not in mat:
        keys = [key for key in mat.keys() if not key.startswith("__")]
        raise KeyError(f"'feat5' not found in {path}; keys={keys}")
    feat5 = np.asarray(mat["feat5"]).squeeze()
    if feat5.shape == (5, 224, 224):
        return normalize_2d(feat5[cyc_index])
    if feat5.shape == (224, 224, 5):
        return normalize_2d(feat5[:, :, cyc_index])
    raise ValueError(f"Unsupported feat5 shape {feat5.shape} in {path}")


class CsvFeatureDataset(Dataset):
    def __init__(self, csv_path: Path, cyc_index: int = 3, path_root: Optional[Path] = None):
        self.csv_path = csv_path
        self.csv_dir = csv_path.parent
        self.cyc_index = cyc_index
        self.path_root = path_root
        self.df = pd.read_csv(csv_path, encoding="utf-8", engine="python")
        self.df.columns = [str(col).strip() for col in self.df.columns]
        required = ["stft_224_path", "p2_1024_path", "p4_1024_path", "label"]
        missing = [col for col in required if col not in self.df.columns]
        if "cyc_path" not in self.df.columns and "feat_mat" not in self.df.columns:
            missing.append("cyc_path or feat_mat")
        if missing:
            raise ValueError(f"{csv_path} missing required columns: {missing}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[index]
        stft_path = resolve_path(row["stft_224_path"], self.csv_dir, self.path_root)
        p2_path = resolve_path(row["p2_1024_path"], self.csv_dir, self.path_root)
        p4_path = resolve_path(row["p4_1024_path"], self.csv_dir, self.path_root)
        use_cyc_path = False
        cyc_path = ""
        if "cyc_path" in row.index:
            use_cyc_path = bool(clean_path(row["cyc_path"]))
            if use_cyc_path:
                cyc_path = resolve_path(row["cyc_path"], self.csv_dir, self.path_root)
        if not cyc_path:
            cyc_path = resolve_path(row["feat_mat"], self.csv_dir, self.path_root)
        if use_cyc_path:
            cyc = load_224_image(cyc_path)
        else:
            cyc = load_cyc_from_feat_mat(cyc_path, self.cyc_index)
        return {
            "stft": torch.from_numpy(load_224_image(stft_path)).unsqueeze(0).float(),
            "cyc": torch.from_numpy(cyc).unsqueeze(0).float(),
            "p2": torch.from_numpy(load_1024_vector(p2_path, ["p2_1024", "p2", "data"])).float(),
            "p4": torch.from_numpy(load_1024_vector(p4_path, ["p4_1024", "p4", "data"])).float(),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
        }


def safe_float(value: object) -> float:
    try:
        if value is None or (isinstance(value, str) and value.strip() == ""):
            return float("nan")
        return float(str(value).replace("dB", "").strip())
    except Exception:
        return float("nan")


def find_csvs(args: argparse.Namespace) -> List[Tuple[str, Path]]:
    items: List[Tuple[str, Path]] = []
    if args.csv:
        for raw in args.csv:
            if "=" in raw:
                name, path = raw.split("=", 1)
            else:
                path_obj = Path(raw)
                name, path = path_obj.stem, raw
            items.append((name, Path(path)))
        return items
    if args.dataset_dir is None:
        raise ValueError("Provide --dataset-dir or --csv.")
    for name in args.datasets:
        if name not in DEFAULT_CSV_NAMES:
            raise ValueError(f"No default CSV name for dataset {name}; use --csv {name}=path.")
        items.append((name, args.dataset_dir / DEFAULT_CSV_NAMES[name]))
    return items


def infer_class_names(csv_paths: Iterable[Path]) -> List[str]:
    label_to_name: Dict[int, str] = {}
    for path in csv_paths:
        if not path.is_file():
            continue
        try:
            df = pd.read_csv(path, usecols=["label", "class_name"], encoding="utf-8", engine="python")
        except Exception:
            continue
        for _, row in df.dropna().drop_duplicates().iterrows():
            label_to_name[int(row["label"])] = str(row["class_name"])
    return [label_to_name.get(i, CLASS_NAMES[i]) for i in range(len(CLASS_NAMES))]


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        if 0 <= int(true) < num_classes and 0 <= int(pred) < num_classes:
            matrix[int(true), int(pred)] += 1
    return matrix


def needs_balanced_snr_accuracy(csv_name: str) -> bool:
    return str(csv_name).upper() in BALANCED_SNR_DATASETS


def balanced_snr_accuracy(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    stats: Dict[str, object] = {}
    range_accuracies: List[float] = []
    for range_name, snr_min, snr_max, include_min, include_max in BALANCED_SNR_RANGES:
        range_rows = []
        for row in rows:
            snr = safe_float(row.get("snr"))
            lower_ok = snr_min <= snr if include_min else snr_min < snr
            upper_ok = snr <= snr_max if include_max else snr < snr_max
            if not math.isnan(snr) and lower_ok and upper_ok:
                range_rows.append(row)
        samples = len(range_rows)
        correct = int(sum(int(row["correct"]) for row in range_rows))
        accuracy = correct / samples if samples else float("nan")
        stats[f"samples_{range_name}"] = samples
        stats[f"correct_{range_name}"] = correct
        stats[f"accuracy_{range_name}"] = accuracy
        range_accuracies.append(accuracy)
    stats["accuracy"] = sum(range_accuracies) / len(range_accuracies)
    return stats


@torch.no_grad()
def evaluate_csv(
    model: nn.Module,
    csv_name: str,
    csv_path: Path,
    args: argparse.Namespace,
    class_names: Sequence[str],
) -> Dict[str, object]:
    meta_df = pd.read_csv(csv_path, encoding="utf-8", engine="python").reset_index(drop=True)
    dataset = CsvFeatureDataset(csv_path, cyc_index=args.cyc_index, path_root=args.path_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=str(args.device).startswith("cuda"),
        drop_last=False,
    )

    rows: List[Dict[str, object]] = []
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    row_ptr = 0

    for batch in loader:
        stft = batch["stft"].to(args.device, non_blocking=True)
        cyc = batch["cyc"].to(args.device, non_blocking=True)
        p2 = batch["p2"].to(args.device, non_blocking=True)
        p4 = batch["p4"].to(args.device, non_blocking=True)
        label = batch["label"].to(args.device, non_blocking=True)

        logits = model(stft, cyc, p2, p4)
        loss = criterion(logits, label)
        prob = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)
        batch_size = int(label.size(0))
        loss_sum += float(loss.item()) * batch_size

        labels_np = label.cpu().numpy()
        preds_np = pred.cpu().numpy()
        probs_np = prob.cpu().numpy()
        for i in range(batch_size):
            meta = meta_df.iloc[row_ptr + i]
            true_i = int(labels_np[i])
            pred_i = int(preds_np[i])
            row = {
                "dataset": csv_name,
                "sample_index": row_ptr + i,
                "true": true_i,
                "pred": pred_i,
                "true_name": class_names[true_i] if 0 <= true_i < len(class_names) else "",
                "pred_name": class_names[pred_i] if 0 <= pred_i < len(class_names) else "",
                "correct": int(true_i == pred_i),
                "snr": safe_float(meta.get("SNR", meta.get("snr", np.nan))),
                "class_name": str(meta.get("class_name", "")),
                "filename": str(meta.get("public_stem", meta.get("filename", meta.get("stem", "")))),
                "mat_path": str(meta.get("signal_path", meta.get("mat_path", ""))),
            }
            for cls_idx, cls_name in enumerate(class_names):
                row[f"prob_{cls_idx}_{cls_name}"] = float(probs_np[i, cls_idx])
            rows.append(row)
        row_ptr += batch_size

    total = len(rows)
    correct = int(sum(int(row["correct"]) for row in rows))
    y_true = [int(row["true"]) for row in rows]
    y_pred = [int(row["pred"]) for row in rows]
    matrix = confusion_matrix(y_true, y_pred, len(class_names))

    out_dir = args.output_dir
    pd.DataFrame(rows).to_csv(out_dir / f"predictions_{csv_name}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(out_dir / f"confusion_{csv_name}.csv", encoding="utf-8-sig")
    result = {
        "dataset": csv_name,
        "csv_path": str(csv_path),
        "samples": total,
        "correct": correct,
        "sample_accuracy": correct / max(total, 1),
        "accuracy": correct / max(total, 1),
        "loss": loss_sum / max(total, 1),
        "rows": rows,
    }
    if needs_balanced_snr_accuracy(csv_name):
        result.update(balanced_snr_accuracy(rows))
    return result


def save_snr_curve(all_rows: Sequence[Dict[str, object]], output_dir: Path) -> None:
    df = pd.DataFrame(all_rows)
    if df.empty or "snr" not in df.columns:
        return
    df["snr"] = pd.to_numeric(df["snr"], errors="coerce")
    df = df.dropna(subset=["snr"])
    if df.empty:
        return

    snr_df = (
        df.groupby(["dataset", "snr"], as_index=False)
        .agg(samples=("correct", "size"), correct=("correct", "sum"))
        .sort_values(["dataset", "snr"])
    )
    snr_df["accuracy"] = snr_df["correct"] / snr_df["samples"].clip(lower=1)
    snr_df.to_csv(output_dir / "snr_accuracy.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(7.0, 4.5), dpi=150)
    for dataset_name, group in snr_df.groupby("dataset"):
        group = group.sort_values("snr")
        plt.plot(group["snr"], group["accuracy"] * 100.0, marker="o", linewidth=1.8, label=str(dataset_name))
    plt.xlabel("SNR (dB)")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "snr_accuracy.png")
    plt.close()


def save_paper_summary(summary: pd.DataFrame, output_dir: Path) -> None:
    row: Dict[str, object] = {}
    for dataset_name in ["D1", "D2"]:
        match = summary[summary["dataset"].astype(str).str.upper() == dataset_name]
        if not match.empty:
            row[f"{dataset_name}_accuracy"] = float(match.iloc[0]["accuracy"])
    for dataset_name in ["D3", "D4"]:
        match = summary[summary["dataset"].astype(str).str.upper() == dataset_name]
        if match.empty:
            continue
        item = match.iloc[0]
        row[f"{dataset_name}_accuracy_neg8_0"] = float(item["accuracy_neg8_0"])
        row[f"{dataset_name}_accuracy_0_20"] = float(item["accuracy_0_20"])
        row[f"{dataset_name}_accuracy"] = float(item["accuracy"])
    if row:
        pd.DataFrame([row]).to_csv(output_dir / "summary_paper.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_items = find_csvs(args)
    missing = [str(path) for _, path in csv_items if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing CSV file(s): {missing}")

    class_names = infer_class_names(path for _, path in csv_items)
    model = load_model(args.checkpoint, args.device)
    print(f"checkpoint: {args.checkpoint}")
    print(f"device    : {args.device}")
    print(f"output    : {args.output_dir.resolve()}")

    summary_rows = []
    all_prediction_rows: List[Dict[str, object]] = []
    for csv_name, csv_path in csv_items:
        result = evaluate_csv(model, csv_name, csv_path, args, class_names)
        all_prediction_rows.extend(result.pop("rows"))
        summary_rows.append(result)
        print(f"{csv_name}: accuracy={result['accuracy']:.4f}, samples={result['samples']}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "summary.csv", index=False, encoding="utf-8-sig")
    save_paper_summary(summary, args.output_dir)
    save_snr_curve(all_prediction_rows, args.output_dir)
    print(f"summary   : {args.output_dir / 'summary.csv'}")
    if (args.output_dir / "summary_paper.csv").is_file():
        print(f"paper sum : {args.output_dir / 'summary_paper.csv'}")
    if (args.output_dir / "snr_accuracy.png").is_file():
        print(f"snr curve : {args.output_dir / 'snr_accuracy.png'}")


if __name__ == "__main__":
    main()
