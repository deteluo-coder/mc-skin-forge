"""生成 GitHub README 展示海报 docs/showcase.png（纯程序化示例皮肤，不含任何用户隐私照片）。"""

from __future__ import annotations

import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.generator import default_skin_spec, generate_skin
from scripts.mc_renderer_3d import render_minecraft_3d


def load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    candidates = (
        [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\Dengb.ttf", r"C:\Windows\Fonts\simhei.ttf"]
        if bold
        else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\Deng.ttf"]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    W, H = 1440, 620
    canvas = Image.new("RGBA", (W, H), (14, 18, 27, 255))
    draw = ImageDraw.Draw(canvas)

    # 微妙深蓝暗色背景网格
    for x in range(0, W, 48):
        draw.line([(x, 0), (x, H)], fill=(25, 32, 46, 255), width=1)
    for y in range(0, H, 48):
        draw.line([(0, y), (W, y)], fill=(25, 32, 46, 255), width=1)

    # 顶部标题条
    f_title = load_font(34, bold=True)
    f_sub = load_font(18, bold=False)
    f_card = load_font(18, bold=True)
    f_tag = load_font(14, bold=False)

    draw.rounded_rectangle([36, 28, 44, 88], radius=4, fill=(59, 130, 246, 255))
    draw.text((58, 24), "MC Skin Forge · 纯本地零 AI 我的世界皮肤工坊", font=f_title, fill=(242, 246, 252, 255))
    draw.text((58, 68), "45ms 纯 CPU 视觉特征解析 · 64× / 128× / 256× 三分辨率 · 独立 3D 浮空外层 · 抖音 9:16 一键出片", font=f_sub, fill=(148, 163, 184, 255))

    cards = [
        ("学院马甲 · 3D 金属圆框", "128×128 精绘高清", {"outfit": "preppy", "glasses": "round_wire", "acc": "none", "hair": "short_textured", "yaw": 26, "pose": "idle"}),
        ("钻石附魔战甲 · 黄金王冠", "抖音热门穿搭", {"outfit": "armor", "glasses": "none", "acc": "crown", "hair": "parted", "yaw": 24, "pose": "wave"}),
        ("国潮新中式 · 细金属方框", "玄黑朱红盘扣", {"outfit": "hanfu", "glasses": "rect_wire", "acc": "none", "hair": "medium_fluffy", "yaw": -24, "pose": "walk"}),
        ("赛博机能风衣 · 3D 耳机", "炭黑荧光青外层", {"outfit": "cyber", "glasses": "sunglasses", "acc": "headphones", "hair": "short_textured", "yaw": -28, "pose": "idle"}),
    ]

    card_w, card_h = 322, 472
    gap = 24
    start_x = (W - (card_w * 4 + gap * 3)) // 2
    top_y = 114

    for i, (title, sub, opt) in enumerate(cards):
        cx = start_x + i * (card_w + gap)
        draw.rounded_rectangle([cx, top_y, cx + card_w, top_y + card_h], radius=14, fill=(23, 28, 39, 255), outline=(48, 58, 78, 255), width=2)

        sp = default_skin_spec()
        sp["outfit"]["style"] = opt["outfit"]
        sp["outfit"]["accessory"] = opt["acc"]
        sp["glasses"]["style"] = opt["glasses"]
        sp["glasses"]["temple_arms"] = opt["glasses"] != "none"
        sp["hair"]["style"] = opt["hair"]
        skin = generate_skin(sp)

        # 底部柔和椭圆光晕
        draw.ellipse([cx + 76, top_y + 345, cx + card_w - 76, top_y + 390], fill=(10, 14, 22, 165))
        im3d = render_minecraft_3d(
            skin, width=290, height=370, yaw_deg=opt["yaw"], pitch_deg=10, dist=56, target_y=16.2,
            pose=opt["pose"], t_sec=0.35, supersample=2
        )
        canvas.alpha_composite(im3d, (cx + 16, top_y + 14))

        # 右上角微型 2D UV 贴图预览
        uv_mini = skin.resize((52, 52), Image.Resampling.NEAREST)
        draw.rounded_rectangle([cx + card_w - 66, top_y + 12, cx + card_w - 10, top_y + 68], radius=6, fill=(14, 18, 26, 220), outline=(66, 78, 102, 255))
        canvas.alpha_composite(uv_mini, (cx + card_w - 64, top_y + 14))

        draw.text((cx + 16, top_y + 398), title, font=f_card, fill=(241, 245, 249, 255))
        draw.text((cx + 16, top_y + 428), sub, font=f_tag, fill=(125, 165, 235, 255))

    out_dir = ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "showcase.png"
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)
    print("Saved GitHub showcase:", out_path)


if __name__ == "__main__":
    main()
