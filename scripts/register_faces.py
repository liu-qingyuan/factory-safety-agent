"""Register employee faces into FACE_DB_DIR.

Directory mode (default): every subfolder of --raw-dir named ``<employee_id>_<name>``
holding images is registered as one employee:

    python scripts/register_faces.py --raw-dir data/faces_raw

Single mode:

    python scripts/register_faces.py --id E001 --name 张三 --images a.jpg b.jpg

Other: ``--list`` prints the gallery, ``--remove E001`` deletes one employee.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from factory_safety.core.config import get_settings  # noqa: E402
from factory_safety.perception.face import InsightFaceRecognizer  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_image(path: Path) -> np.ndarray | None:
    # imdecode handles non-ASCII paths, unlike cv2.imread on some platforms
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def load_images(paths: list[Path]) -> list[np.ndarray]:
    imgs = []
    for p in paths:
        img = read_image(p)
        if img is None:
            print(f"  skip unreadable {p}", file=sys.stderr)
        else:
            imgs.append(img)
    return imgs


def parse_folder_name(name: str) -> tuple[str, str]:
    emp_id, sep, person = name.partition("_")
    return emp_id, (person if sep and person else emp_id)


def register_one(rec: InsightFaceRecognizer, emp_id: str, name: str, paths: list[Path]) -> bool:
    imgs = load_images(paths)
    try:
        rec.register(emp_id, name, imgs)
    except ValueError as e:
        print(f"FAIL {emp_id} {name}: {e}", file=sys.stderr)
        return False
    print(f"OK   {emp_id} {name} ({len(imgs)} image(s))")
    return True


def main(argv: list[str] | None = None) -> int:
    cfg = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/faces_raw", help="folder of <employee_id>_<name>/ subfolders")
    ap.add_argument("--id", help="employee id (single mode)")
    ap.add_argument("--name", help="employee name (single mode)")
    ap.add_argument("--images", nargs="+", type=Path, help="image files (single mode)")
    ap.add_argument("--db-dir", default=cfg.face_db_dir, help="gallery dir (default FACE_DB_DIR)")
    ap.add_argument("--model", default="buffalo_s", help="insightface model pack")
    ap.add_argument("--list", action="store_true", help="list registered employees and exit")
    ap.add_argument("--remove", metavar="EMPLOYEE_ID", help="remove an employee and exit")
    args = ap.parse_args(argv)

    rec = InsightFaceRecognizer(
        db_dir=args.db_dir, threshold=cfg.face_match_threshold, model_name=args.model
    )

    if args.list:
        for emp_id, name in sorted(rec.list_employees().items()):
            print(f"{emp_id}\t{name}")
        return 0
    if args.remove:
        ok = rec.remove(args.remove)
        print("removed" if ok else "not found")
        return 0 if ok else 1

    if args.id or args.images:
        if not (args.id and args.images):
            ap.error("--id and --images are required together")
        ok = register_one(rec, args.id, args.name or args.id, args.images)
        return 0 if ok else 1

    raw = Path(args.raw_dir)
    if not raw.is_dir():
        ap.error(f"{raw} is not a directory")
    folders = sorted(p for p in raw.iterdir() if p.is_dir())
    if not folders:
        print(f"no employee folders under {raw}", file=sys.stderr)
        return 1
    failed = 0
    for folder in folders:
        emp_id, name = parse_folder_name(folder.name)
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)
        if not register_one(rec, emp_id, name, paths):
            failed += 1
    print(f"done: {len(folders) - failed} registered, {failed} failed -> {args.db_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
