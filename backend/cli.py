"""
MC Skin Forge 命令行批量自动生成工具（纯本地离线，无需启动浏览器）

用法示例：
  python -m backend.cli face.jpg -o output/ --all
  python -m backend.cli ./photos_folder/ -o output/ --res 64 --outfit hoodie
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image, ImageOps

from .analyzer import analyze_portrait
from .generator import generate_skin
from .validator import validate_skin

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def process_one(src_path: Path, out_dir: Path, res: str, face_mode: str, outfit: str | None, all_modes: bool) -> None:
    img = ImageOps.exif_transpose(Image.open(src_path)).convert("RGB")
    result = analyze_portrait(img)
    spec = result["skin_spec"]
    if outfit:
        spec["outfit"]["style"] = outfit

    stem = src_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [("64", "crafted"), ("128", "crafted"), ("256", "photo")] if all_modes else [(res, face_mode)]
    print(f"[解析完成] {src_path.name} -> {result['meta']['summary']}")
    for r, fm in targets:
        sp = json.loads(json.dumps(spec))
        sp["resolution"] = r
        sp["face_mode"] = fm
        skin = generate_skin(sp, source_image=img)
        val = validate_skin(skin)
        out_path = out_dir / f"{stem}_mc_{fm}_{r}x{r}.png"
        skin.save(out_path, format="PNG", optimize=True)
        print(f"  ├─ 导出 {out_path.name} (质检评分 {val['score']}/100, 合规={val['valid']})")

    (out_dir / f"{stem}_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="MC Skin Forge：纯本地照片自动生成我的世界皮肤 CLI")
    parser.add_argument("input", help="输入人像图片路径，或包含多张图片的文件夹")
    parser.add_argument("-o", "--output", default="output", help="输出目录（默认 output/）")
    parser.add_argument("--res", choices=["64", "128", "256"], default="128", help="输出分辨率（默认 128）")
    parser.add_argument("--mode", choices=["crafted", "photo"], default="crafted", help="面部模式：crafted 精绘像素 / photo 原图贴脸")
    parser.add_argument("--outfit", choices=["auto_match", "preppy", "hoodie", "suit", "jacket", "armor", "hanfu", "cyber", "steve"], default=None, help="指定服装风格（留空则自动推荐）")
    parser.add_argument("--all", action="store_true", help="同时导出 64×64、128×128 精绘与 256×256 原图贴脸三件套")
    args = parser.parse_args()

    inp = Path(args.input)
    out = Path(args.output)
    if inp.is_dir():
        files = [p for p in sorted(inp.iterdir()) if p.suffix.lower() in IMG_EXTS]
        if not files:
            print("未在目录中找到支持的图片文件。")
            return
        for p in files:
            process_one(p, out, args.res, args.mode, args.outfit, args.all)
    elif inp.is_file():
        process_one(inp, out, args.res, args.mode, args.outfit, args.all)
    else:
        print(f"找不到输入路径：{inp}")


if __name__ == "__main__":
    main()
