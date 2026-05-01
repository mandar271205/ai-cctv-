from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune weapon model with hard negatives")
    parser.add_argument("--base-model", default="models/weapon-yolov8n-v2.pt")
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="weapon_ft")
    parser.add_argument("--name", default="hard_neg_v3")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not Path(args.base_model).exists():
        raise FileNotFoundError(f"Base model not found: {args.base_model}")
    if not Path(args.data).exists():
        raise FileNotFoundError(f"Dataset config not found: {args.data}")

    model = YOLO(args.base_model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=0.001,
        lrf=0.01,
        patience=10,
        save=True,
        project=args.project,
        name=args.name,
        degrees=15,
        shear=5,
        perspective=0.001,
        flipud=0.0,
        fliplr=0.5,
    )
    print(f"Best model will be under: {args.project}/{args.name}/weights/best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

