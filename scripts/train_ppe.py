"""Fine-tune YOLO11n on Construction-PPE (CPU defaults from HANDOFF section 3).

    python scripts/download_assets.py          # once: weights/yolo11n.pt + datasets/construction-ppe
    nohup python scripts/train_ppe.py > outputs/train.log 2>&1 &

Defaults: imgsz=512 epochs=40 time=1.3 (hours; ultralytics stops at whichever comes
first) batch=16 device=cpu workers=2. On a GPU (e.g. Colab T4) use
``--device 0 --imgsz 640 --epochs 100 --time 0``.

When training finishes, runs/detect/<name>/weights/best.pt is copied to
weights/ppe_yolo11n.pt (the default DETECTOR_WEIGHTS).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from download_assets import write_dataset_yaml  # noqa: E402


def resolve_data(data: str | None, datasets_dir: Path) -> str:
    """Return a data yaml whose `path` points at our datasets/construction-ppe."""
    if data:
        return data
    dataset_dir = datasets_dir / "construction-ppe"
    if not (dataset_dir / "images" / "train").is_dir():
        raise SystemExit(f"{dataset_dir} not found; run scripts/download_assets.py first")
    return str(write_dataset_yaml(dataset_dir))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "weights" / "yolo11n.pt"), help="pretrained weights")
    ap.add_argument("--data", default=None, help="data yaml (default: datasets/construction-ppe.yaml, generated)")
    ap.add_argument("--datasets-dir", type=Path, default=ROOT / "datasets")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--time", type=float, default=1.3, help="max training hours (0 = no limit)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", default=str(ROOT / "runs" / "detect"))
    ap.add_argument("--name", default="ppe_yolo11n")
    ap.add_argument("--out", type=Path, default=ROOT / "weights" / "ppe_yolo11n.pt")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    model_path = args.model
    if not Path(model_path).exists():
        print(f"[warn] {model_path} missing; ultralytics will try to download yolo11n.pt")
        model_path = "yolo11n.pt"
    data = resolve_data(args.data, args.datasets_dir)
    print(f"[train] model={model_path} data={data} imgsz={args.imgsz} epochs={args.epochs} "
          f"time={args.time} batch={args.batch} device={args.device} workers={args.workers}", flush=True)

    train_kwargs = dict(
        data=data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.device,
        workers=args.workers, project=args.project, name=args.name, exist_ok=True,
    )
    if args.time and args.time > 0:
        train_kwargs["time"] = args.time
    model = YOLO(model_path)
    model.train(**train_kwargs)

    save_dir = Path(getattr(model.trainer, "save_dir", Path(args.project) / args.name))
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        best = save_dir / "weights" / "last.pt"
    if not best.exists():
        print(f"[error] no best.pt/last.pt under {save_dir / 'weights'}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.out)
    print(f"[ok] copied {best} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
