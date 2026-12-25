"""
三分辨率程序化 + 原图融合 Minecraft 皮肤渲染引擎

支持输出：
- 64×64  原版标准皮肤（Java 官方 / 基岩版 100% 原生兼容）
- 128×128 精绘高清皮肤（16×16 精细五官 + 完整 3D 浮空外层，基岩版原生 / Java HD Mod）
- 256×256 原图贴脸融合皮肤（32×32 人像面部自动融合 + 左右侧面/耳部过渡 + 1px 精准 3D 眼镜外层）

全程严格遵循 Minecraft 1.8+ 现代双层皮肤 UV 坐标规范，零越界、零模糊杂边。
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

from PIL import Image, ImageEnhance, ImageOps

from .analyzer import adjust_hsv_rgb, hex_to_rgb, lerp_rgb


def hex_rgba(h: str, a: int = 255) -> Tuple[int, int, int, int]:
    r, g, b = hex_to_rgb(h)
    return (r, g, b, a)


def lerp_rgba(c1: Tuple[int, int, int, int], c2: Tuple[int, int, int, int], t: float) -> Tuple[int, int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(4))  # type: ignore


def hash2d(x: int, y: int, seed: int = 17) -> float:
    n = (x * 374761393 + y * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def jitter_rgba(rgba: Tuple[int, int, int, int], x: int, y: int, amount: int = 4, seed: int = 1) -> Tuple[int, int, int, int]:
    r, g, b, a = rgba
    if a == 0 or amount <= 0:
        return rgba
    d = int(round((hash2d(x, y, seed) - 0.5) * 2 * amount))
    return (max(0, min(255, r + d)), max(0, min(255, g + d)), max(0, min(255, b + d)), a)


def put_px(img: Image.Image, x: int, y: int, col: Tuple[int, int, int, int]) -> None:
    if 0 <= x < img.width and 0 <= y < img.height:
        img.putpixel((x, y), col)


def fill_rect(img: Image.Image, x0: int, y0: int, w: int, h: int, col: Tuple[int, int, int, int], noise: int = 0, seed: int = 1) -> None:
    for y in range(y0, y0 + h):
        for x in range(x0, x0 + w):
            put_px(img, x, y, jitter_rgba(col, x, y, noise, seed) if noise else col)


def default_skin_spec() -> Dict[str, Any]:
    return {
        "resolution": "128",
        "face_mode": "crafted",
        "arm_model": "classic",
        "palette": {
            "skin_hi": "#eae0d1",
            "skin_light": "#dcc4a7",
            "skin_base": "#d0a784",
            "skin_warm": "#c89973",
            "skin_mid": "#bc8c67",
            "skin_shade": "#a67654",
            "skin_deep": "#8e5d40",
            "brow_dark": "#3b291f",
            "brow_mid": "#553e2e",
            "hair_deep": "#1b130f",
            "hair_dark": "#291e17",
            "hair_mid": "#3b2b21",
            "hair_hi": "#503b2e",
            "iris_dark": "#231c18",
            "iris_mid": "#3d3127",
            "mouth_line": "#9c5240",
            "lip_lower": "#cc9180",
            "glasses_frame": "#785f48",
            "outfit_primary": "#29374d",
            "outfit_accent": "#7a3034",
            "outfit_shirt": "#ece9e2",
            "pants_color": "#333a47",
            "shoe_color": "#241f1c",
        },
        "face_features": {
            "expression": "calm",
            "brow_style": "asymmetric",
            "brow_tilt": -0.05,
            "eye_style": "almond",
            "nose_highlight": True,
            "stubble": True,
            "blush": False,
        },
        "hair": {
            "style": "short_textured",
            "hat_volume": True,
        },
        "glasses": {
            "style": "round_wire",
            "lens_tint": True,
            "temple_arms": True,
            "geo": {"l_cx": 0.14, "l_cy": 0.35, "l_rad": 0.22, "r_cx": 0.74, "r_cy": 0.41, "r_rad": 0.22, "bridge_y": 0.30},
        },
        "outfit": {
            "style": "preppy",
            "accessory": "none",
        },
        "overlays": {
            "enable_hat": True,
            "enable_body_layers": True,
        },
        "crop_box": [0.0, 0.0, 1.0, 1.0],
    }


def merge_spec(user_spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = default_skin_spec()
    if not user_spec:
        return base
    for k, v in user_spec.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            for sk, sv in v.items():
                if isinstance(sv, dict) and isinstance(base[k].get(sk), dict):
                    base[k][sk].update(sv)
                else:
                    base[k][sk] = sv
        else:
            base[k] = v
    return base


def _build_palette(spec: Dict[str, Any]) -> Dict[str, Tuple[int, int, int, int]]:
    p = spec["palette"]
    gf_rgb = hex_to_rgb(p["glasses_frame"])
    gf_dark = adjust_hsv_rgb(gf_rgb, sat_mul=1.08, val_mul=0.68)
    gf_light = adjust_hsv_rgb(gf_rgb, sat_mul=0.88, val_mul=1.35)
    gf_spec = adjust_hsv_rgb(gf_rgb, sat_mul=0.58, val_mul=1.75)

    mouth_rgb = hex_to_rgb(p["mouth_line"])
    mouth_corner = adjust_hsv_rgb(mouth_rgb, sat_mul=1.1, val_mul=0.78)
    lip_rgb = hex_to_rgb(p["lip_lower"])
    lip_hi = adjust_hsv_rgb(lip_rgb, sat_mul=0.90, val_mul=1.08)

    brow_mid_rgb = hex_to_rgb(p["brow_mid"])
    brow_soft = lerp_rgb(brow_mid_rgb, hex_to_rgb(p["skin_base"]), 0.42)
    lash_rgb = lerp_rgb(hex_to_rgb(p["brow_dark"]), hex_to_rgb(p["iris_dark"]), 0.45)

    return {
        "skin_hi": hex_rgba(p["skin_hi"]),
        "skin_light": hex_rgba(p["skin_light"]),
        "skin_base": hex_rgba(p["skin_base"]),
        "skin_warm": hex_rgba(p["skin_warm"]),
        "skin_mid": hex_rgba(p["skin_mid"]),
        "skin_shade": hex_rgba(p["skin_shade"]),
        "skin_deep": hex_rgba(p["skin_deep"]),
        "brow_dark": hex_rgba(p["brow_dark"]),
        "brow_mid": hex_rgba(p["brow_mid"]),
        "brow_soft": (*brow_soft, 255),
        "hair_deep": hex_rgba(p["hair_deep"]),
        "hair_dark": hex_rgba(p["hair_dark"]),
        "hair_mid": hex_rgba(p["hair_mid"]),
        "hair_hi": hex_rgba(p["hair_hi"]),
        "sclera": (232, 226, 218, 255),
        "sclera_shade": (198, 186, 173, 255),
        "iris_dark": hex_rgba(p["iris_dark"]),
        "iris_mid": hex_rgba(p["iris_mid"]),
        "lash": (*lash_rgb, 255),
        "nostril": lerp_rgba(hex_rgba(p["skin_shade"]), hex_rgba(p["skin_deep"]), 0.60),
        "mouth_corner": (*mouth_corner, 255),
        "mouth_line": hex_rgba(p["mouth_line"]),
        "lip_lower": hex_rgba(p["lip_lower"]),
        "lip_hi": (*lip_hi, 255),
        "stubble": lerp_rgba(hex_rgba(p["skin_warm"]), hex_rgba(p["skin_shade"]), 0.55),
        "blush": lerp_rgba(hex_rgba(p["skin_base"]), (224, 134, 128, 255), 0.34),
        "glass_dark": (*gf_dark, 255),
        "glass_base": (*gf_rgb, 255),
        "glass_light": (*gf_light, 255),
        "glass_spec": (*gf_spec, 255),
        "lens_tint": (222, 228, 190, 28),
        "lens_sun": (24, 28, 36, 224),
        "lens_glint": (250, 252, 242, 76),
    }


def _draw_hair_rect(img: Image.Image, pal: Dict[str, Any], x0: int, y0: int, w: int, h: int, seed: int = 11, vertical: bool = True) -> None:
    for dy in range(h):
        for dx in range(w):
            strand = hash2d(dx, dy // 2, seed) if vertical else hash2d(dx // 2, dy, seed)
            fine = hash2d(dx, dy, seed + 5)
            v = strand * 0.72 + fine * 0.28
            if v < 0.22:
                c = pal["hair_deep"]
            elif v < 0.60:
                c = pal["hair_dark"]
            elif v < 0.86:
                c = pal["hair_mid"]
            else:
                c = pal["hair_hi"]
            if dy < max(1, h // 4) and v > 0.72:
                c = pal["hair_hi"]
            put_px(img, x0 + dx, y0 + dy, c)


# ==============================================================================
# 1. 128x128 精绘高清头部（16x16 面部 + 16x16 3D 外层）
# ==============================================================================
def _draw_crafted_head_128(img: Image.Image, spec: Dict[str, Any], pal: Dict[str, Any]) -> None:
    fx, fy = 16, 16
    ff = spec["face_features"]
    hair_style = spec["hair"]["style"]
    hat_vol = spec["hair"]["hat_volume"]
    enable_hat = spec["overlays"]["enable_hat"]

    # 1) 肤色基底渐变
    for dy in range(16):
        for dx in range(16):
            edge = abs((dx - 7.5) / 7.5)
            if dy <= 4 and abs(dx - 7.5) < 4.5:
                c = lerp_rgba(pal["skin_hi"], pal["skin_light"], abs(dx - 7.5) / 5.0)
            elif dy <= 9:
                c = lerp_rgba(pal["skin_light"], pal["skin_base"], edge * 0.82) if dx < 7 else lerp_rgba(pal["skin_base"], pal["skin_warm"], edge * 0.88)
            else:
                c = lerp_rgba(pal["skin_warm"], pal["skin_mid"], min(1.0, edge * 0.82 + (dy - 10) * 0.07))
            if dx in (0, 15):
                c = lerp_rgba(c, pal["skin_shade"], 0.48)
            if dy == 15:
                c = lerp_rgba(c, pal["skin_shade"], 0.40)
            put_px(img, fx + dx, fy + dy, jitter_rgba(c, dx, dy, 3, 42))

    # 2) 前额发际线（随发型变化）
    if hair_style == "buzz":
        _draw_hair_rect(img, pal, fx, fy, 16, 1, seed=21)
        for dx in (0, 15):
            put_px(img, fx + dx, fy + 1, pal["hair_mid"])
    elif hair_style == "parted":
        _draw_hair_rect(img, pal, fx, fy, 16, 2, seed=21)
        for dx in (0, 1, 2, 3, 10, 11, 12, 13, 14, 15):
            put_px(img, fx + dx, fy + 2, pal["hair_dark"])
        for dx in (0, 1, 13, 14, 15):
            put_px(img, fx + dx, fy + 3, pal["hair_mid"])
    elif hair_style == "medium_fluffy":
        _draw_hair_rect(img, pal, fx, fy, 16, 3, seed=21)
        for dx in (0, 1, 2, 6, 7, 13, 14, 15):
            put_px(img, fx + dx, fy + 3, pal["hair_dark"])
        for dx in (0, 15):
            put_px(img, fx + dx, fy + 4, pal["hair_dark"])
            put_px(img, fx + dx, fy + 5, pal["hair_mid"])
    elif hair_style == "long_straight":
        _draw_hair_rect(img, pal, fx, fy, 16, 2, seed=21)
        for dy in range(2, 16):
            put_px(img, fx + 0, fy + dy, pal["hair_dark"] if dy % 2 == 0 else pal["hair_mid"])
            put_px(img, fx + 15, fy + dy, pal["hair_dark"] if dy % 2 == 1 else pal["hair_mid"])
        for dx in (1, 2, 13, 14):
            put_px(img, fx + dx, fy + 2, pal["hair_dark"])
            put_px(img, fx + dx, fy + 3, pal["hair_mid"])
    else:  # short_textured / ponytail
        _draw_hair_rect(img, pal, fx, fy, 16, 2, seed=21)
        for dx in (0, 1, 14, 15):
            put_px(img, fx + dx, fy + 2, pal["hair_dark"])
        for dx in (0, 15):
            put_px(img, fx + dx, fy + 3, pal["hair_mid"])
            put_px(img, fx + dx, fy + 4, pal["hair_dark"])

    # 发际线柔阴影
    if hair_style != "buzz":
        for dx in range(2, 14):
            c = img.getpixel((fx + dx, fy + 2))
            if c not in (pal["hair_dark"], pal["hair_mid"], pal["hair_deep"], pal["hair_hi"]):
                put_px(img, fx + dx, fy + 2, lerp_rgba(c, pal["skin_shade"], 0.20))

    # 3) 眉毛（支持不对称眉形/一字眉/弯眉/粗眉）
    bstyle = ff["brow_style"]
    tilt = ff.get("brow_tilt", 0.0)
    # 左眉
    if bstyle == "asymmetric" and tilt <= 0:
        put_px(img, fx + 2, fy + 3, pal["brow_soft"])
        put_px(img, fx + 3, fy + 3, pal["brow_mid"])
        put_px(img, fx + 4, fy + 3, pal["brow_soft"])
        for dx, col in [(1, "brow_soft"), (2, "brow_dark"), (3, "brow_dark"), (4, "brow_mid"), (5, "brow_soft")]:
            put_px(img, fx + dx, fy + 4, pal[col])
    elif bstyle == "thick":
        for dx in range(2, 6):
            put_px(img, fx + dx, fy + 3, pal["brow_mid"])
            put_px(img, fx + dx, fy + 4, pal["brow_dark"])
    elif bstyle == "arched":
        put_px(img, fx + 2, fy + 4, pal["brow_mid"])
        put_px(img, fx + 3, fy + 3, pal["brow_dark"])
        put_px(img, fx + 4, fy + 3, pal["brow_dark"])
        put_px(img, fx + 5, fy + 4, pal["brow_mid"])
    else:
        for dx, col in [(2, "brow_mid"), (3, "brow_dark"), (4, "brow_dark"), (5, "brow_mid")]:
            put_px(img, fx + dx, fy + 4, pal[col])

    # 右眉
    if bstyle == "asymmetric" and tilt > 0:
        put_px(img, fx + 11, fy + 3, pal["brow_soft"])
        put_px(img, fx + 12, fy + 3, pal["brow_mid"])
        put_px(img, fx + 13, fy + 3, pal["brow_soft"])
        for dx, col in [(10, "brow_soft"), (11, "brow_mid"), (12, "brow_dark"), (13, "brow_dark"), (14, "brow_soft")]:
            put_px(img, fx + dx, fy + 4, pal[col])
    elif bstyle == "thick":
        for dx in range(10, 14):
            put_px(img, fx + dx, fy + 3, pal["brow_mid"])
            put_px(img, fx + dx, fy + 4, pal["brow_dark"])
    elif bstyle == "arched":
        put_px(img, fx + 10, fy + 4, pal["brow_mid"])
        put_px(img, fx + 11, fy + 3, pal["brow_dark"])
        put_px(img, fx + 12, fy + 3, pal["brow_dark"])
        put_px(img, fx + 13, fy + 4, pal["brow_mid"])
    else:
        for dx, col in [(10, "brow_soft"), (11, "brow_dark"), (12, "brow_dark"), (13, "brow_dark"), (14, "brow_mid")]:
            put_px(img, fx + dx, fy + 4, pal[col])
        for dx, col in [(11, "brow_soft"), (12, "brow_mid"), (13, "brow_soft")]:
            put_px(img, fx + dx, fy + 3, pal[col])

    # 4) 眼睛（支持杏眼/圆眼/酷眯眼）
    expr = ff["expression"]
    estyle = ff.get("eye_style", "almond")
    for is_right, xs in [(False, (2, 3, 4, 5)), (True, (10, 11, 12, 13))]:
        x0, x1, x2, x3 = xs
        if expr == "cool":
            for dx in xs:
                put_px(img, fx + dx, fy + 6, pal["lash"])
            put_px(img, fx + x0, fy + 7, pal["sclera_shade"] if is_right else pal["sclera"])
            put_px(img, fx + x1, fy + 7, pal["iris_dark"])
            put_px(img, fx + x2, fy + 7, pal["iris_dark"])
            put_px(img, fx + x3, fy + 7, pal["sclera"] if is_right else pal["sclera_shade"])
        elif estyle == "round":
            put_px(img, fx + x1, fy + 6, pal["iris_dark"])
            put_px(img, fx + x2, fy + 6, pal["iris_mid"])
            put_px(img, fx + x0, fy + 6, pal["sclera"])
            put_px(img, fx + x3, fy + 6, pal["sclera"])
            put_px(img, fx + x0, fy + 7, pal["sclera"])
            put_px(img, fx + x1, fy + 7, pal["iris_dark"])
            put_px(img, fx + x2, fy + 7, pal["iris_dark"])
            put_px(img, fx + x3, fy + 7, pal["sclera"])
        else:  # almond
            put_px(img, fx + x0, fy + 6, lerp_rgba(pal["skin_base"], pal["lash"], 0.42))
            put_px(img, fx + x1, fy + 6, pal["lash"])
            put_px(img, fx + x2, fy + 6, pal["lash"])
            put_px(img, fx + x3, fy + 6, lerp_rgba(pal["skin_base"], pal["lash"], 0.42))
            put_px(img, fx + x0, fy + 7, pal["sclera_shade"] if is_right else pal["sclera"])
            put_px(img, fx + x1, fy + 7, pal["iris_dark"])
            put_px(img, fx + x2, fy + 7, pal["iris_mid"])
            put_px(img, fx + x3, fy + 7, pal["sclera"] if is_right else pal["sclera_shade"])
        for dx in xs:
            c = img.getpixel((fx + dx, fy + 8))
            put_px(img, fx + dx, fy + 8, lerp_rgba(c, pal["skin_shade"], 0.20))

    # 腮红（可选）
    if ff.get("blush"):
        for dx in (2, 3, 12, 13):
            put_px(img, fx + dx, fy + 9, pal["blush"])

    # 5) 鼻子（鼻梁高光 + 柔和鼻翼阴影）
    if ff.get("nose_highlight", True):
        for dy in (6, 7, 8, 9):
            put_px(img, fx + 7, fy + dy, pal["skin_hi"])
        for dy in (7, 8, 9):
            put_px(img, fx + 8, fy + dy, pal["skin_light"])
    put_px(img, fx + 6, fy + 10, lerp_rgba(pal["skin_mid"], pal["nostril"], 0.62))
    put_px(img, fx + 7, fy + 10, pal["skin_mid"])
    put_px(img, fx + 8, fy + 10, pal["skin_mid"])
    put_px(img, fx + 9, fy + 10, lerp_rgba(pal["skin_mid"], pal["nostril"], 0.62))

    # 6) 嘴型与轻微胡茬阴影
    if ff.get("stubble"):
        for dx in (5, 9, 10):
            put_px(img, fx + dx, fy + 11, lerp_rgba(pal["skin_warm"], pal["stubble"], 0.55))

    if expr == "happy":
        put_px(img, fx + 5, fy + 12, pal["mouth_corner"])
        for dx in (6, 7, 8, 9):
            put_px(img, fx + dx, fy + 12, (242, 238, 232, 255))
        put_px(img, fx + 10, fy + 12, pal["mouth_corner"])
        for dx in (6, 7, 8, 9):
            put_px(img, fx + dx, fy + 13, pal["lip_lower"])
    elif expr == "smile":
        put_px(img, fx + 5, fy + 11, pal["mouth_corner"])
        put_px(img, fx + 10, fy + 11, pal["mouth_corner"])
        for dx in (6, 7, 8, 9):
            put_px(img, fx + dx, fy + 12, pal["mouth_line"])
            put_px(img, fx + dx, fy + 13, pal["lip_hi"] if dx in (7, 8) else pal["lip_lower"])
    else:  # calm / cool
        put_px(img, fx + 5, fy + 12, pal["mouth_corner"])
        for dx in (6, 7, 8, 9):
            put_px(img, fx + dx, fy + 12, pal["mouth_line"])
        put_px(img, fx + 10, fy + 12, pal["mouth_corner"])
        put_px(img, fx + 6, fy + 13, pal["lip_hi"])
        put_px(img, fx + 7, fy + 13, pal["lip_hi"])
        put_px(img, fx + 8, fy + 13, pal["lip_lower"])
        put_px(img, fx + 9, fy + 13, lerp_rgba(pal["lip_lower"], pal["skin_warm"], 0.45))

    for dx in (6, 7, 8):
        put_px(img, fx + dx, fy + 14, lerp_rgba(pal["skin_mid"], pal["skin_shade"], 0.58))

    # 7) 头部其余 5 面（顶、底、背、左右侧面与耳朵）
    _draw_head_sides_and_back(img, pal, scale=2, hair_style=hair_style)

    # 8) 3D Hat 外层（眼镜、镜腿、发丝体积、耳机/鸭舌帽）
    if enable_hat:
        _draw_hat_128(img, spec, pal, hat_vol=hat_vol)


def _draw_head_sides_and_back(img: Image.Image, pal: Dict[str, Any], scale: int, hair_style: str) -> None:
    U = 8 * scale
    # Top (U, 0), Bottom (2U, 0), Back (3U, U)
    _draw_hair_rect(img, pal, U, 0, U, U, seed=31, vertical=False)
    back_hair_h = U if hair_style == "long_straight" else (int(U * 0.68) if hair_style == "buzz" else int(U * 0.86))
    _draw_hair_rect(img, pal, 3 * U, U, U, back_hair_h, seed=32, vertical=True)
    if back_hair_h < U:
        fill_rect(img, 3 * U, U + back_hair_h, U, U - back_hair_h, pal["skin_shade"], noise=3, seed=33)
    fill_rect(img, 2 * U, 0, U, U, pal["skin_shade"], noise=3, seed=34)
    fill_rect(img, 2 * U + U // 5, U // 5, U - 2 * (U // 5), U - 2 * (U // 5), pal["skin_mid"], noise=2, seed=35)

    # 马尾发圈装饰（背面）
    if hair_style == "ponytail":
        tx = 3 * U + int(U * 0.38)
        ty = U + int(U * 0.38)
        tw = max(2, U // 4)
        fill_rect(img, tx, ty, tw, max(1, scale), pal["mouth_line"])
        _draw_hair_rect(img, pal, tx, ty + max(1, scale), tw, U - (ty - U) - max(1, scale), seed=85)

    # Right side (0, U) & Left side (2U, U)
    for side_x, is_left in [(0, False), (2 * U, True)]:
        fill_rect(img, side_x, U, U, U, pal["skin_mid"], noise=3, seed=36 if not is_left else 46)
        top_band = max(1, int(U * (0.16 if hair_style == "buzz" else 0.25)))
        _draw_hair_rect(img, pal, side_x, U, U, top_band, seed=37 if not is_left else 47)

        if hair_style == "long_straight":
            _draw_hair_rect(img, pal, side_x, U + top_band, U, U - top_band, seed=38 if not is_left else 48)
        else:
            back_w = int(U * (0.38 if hair_style == "buzz" else 0.50))
            back_h = int(U * (0.45 if hair_style == "buzz" else 0.62))
            if not is_left:
                _draw_hair_rect(img, pal, side_x, U + top_band, back_w, back_h, seed=38)
                _draw_hair_rect(img, pal, side_x + int(U * 0.74), U + top_band, max(1, U // 8), int(U * 0.28), seed=40)
                ex = side_x + int(U * 0.44)
            else:
                _draw_hair_rect(img, pal, side_x + U - back_w, U + top_band, back_w, back_h, seed=48)
                _draw_hair_rect(img, pal, side_x + int(U * 0.14), U + top_band, max(1, U // 8), int(U * 0.28), seed=50)
                ex = side_x + int(U * 0.32)
            ey = U + int(U * 0.44)
            ew, eh = max(1, U // 4), max(2, int(U * 0.30))
            fill_rect(img, ex, ey, ew, eh, pal["skin_base"], noise=2, seed=41)
            if scale >= 2:
                fill_rect(img, ex + ew // 3, ey + eh // 4, max(1, ew // 3), max(1, eh // 2), pal["skin_shade"])


def _draw_hat_128(img: Image.Image, spec: Dict[str, Any], pal: Dict[str, Any], hat_vol: bool = True) -> None:
    hx, hy = 80, 16
    hair_style = spec["hair"]["style"]
    g_cfg = spec["glasses"]
    g_style = g_cfg["style"]
    acc = spec["outfit"].get("accessory", "none")

    # 1) 立体头发刘海与发顶体积
    if hat_vol and hair_style != "buzz":
        for dx in range(16):
            c = pal["hair_dark"] if hash2d(dx, 0, 77) < 0.55 else pal["hair_mid"]
            if dx in (4, 5, 9, 10, 11):
                c = pal["hair_hi"]
            put_px(img, hx + dx, hy + 0, c)
        tufts = (0, 1, 2, 3, 10, 11, 12, 13, 14, 15) if hair_style == "parted" else (0, 1, 2, 6, 7, 13, 14, 15)
        for dx in tufts:
            put_px(img, hx + dx, hy + 1, pal["hair_dark"] if dx in (0, 1, 14, 15) else pal["hair_mid"])
        if hair_style in ("medium_fluffy", "parted"):
            for dx in (0, 1, 2, 13, 14, 15):
                put_px(img, hx + dx, hy + 2, pal["hair_dark"])
        else:
            for dx in (0, 15):
                put_px(img, hx + dx, hy + 2, pal["hair_dark"])

        # Top/Back Hat 轻微发束纹理
        for dx in range(16):
            for dy in range(16):
                if hash2d(dx, dy, 99) > 0.66:
                    put_px(img, 80 + dx, dy, pal["hair_hi"] if hash2d(dx, dy, 100) > 0.5 else pal["hair_mid"])
        for dy in range(12):
            for dx in range(16):
                if hash2d(dx, dy, 102) > 0.70:
                    put_px(img, 112 + dx, 16 + dy, pal["hair_dark"])

    # 2) 3D 浮空眼镜 + 两侧镜腿
    if g_style != "none":
        ty = 5
        with_tint = g_cfg.get("lens_tint", True)
        if g_style == "round_wire":
            def draw_round(x0: int) -> None:
                rim = [
                    (1, 0, "glass_base"), (2, 0, "glass_light"), (3, 0, "glass_base"), (4, 0, "glass_dark"),
                    (0, 1, "glass_base"), (5, 1, "glass_dark"),
                    (0, 2, "glass_dark"), (5, 2, "glass_base"),
                    (0, 3, "glass_base"), (5, 3, "glass_light"),
                    (0, 4, "glass_light"), (5, 4, "glass_light"),
                    (1, 5, "glass_base"), (2, 5, "glass_spec"), (3, 5, "glass_spec"), (4, 5, "glass_light"),
                ]
                if with_tint:
                    for ly in range(1, 5):
                        for lx in range(1, 5):
                            put_px(img, hx + x0 + lx, hy + ty + ly, pal["lens_tint"])
                    put_px(img, hx + x0 + 1, hy + ty + 1, pal["lens_glint"])
                for rx, ry, k in rim:
                    put_px(img, hx + x0 + rx, hy + ty + ry, pal[k])
            draw_round(1)
            draw_round(9)
            put_px(img, hx + 7, hy + ty + 1, pal["glass_base"])
            put_px(img, hx + 8, hy + ty + 1, pal["glass_light"])
            put_px(img, hx + 0, hy + ty + 1, pal["glass_base"])
            put_px(img, hx + 15, hy + ty + 1, pal["glass_base"])
        elif g_style in ("rect_wire", "thick_black"):
            col_main = (30, 32, 38, 255) if g_style == "thick_black" else pal["glass_base"]
            col_hi = (58, 62, 72, 255) if g_style == "thick_black" else pal["glass_light"]
            for x0 in (1, 9):
                if with_tint:
                    for ly in range(1, 4):
                        for lx in range(1, 5):
                            put_px(img, hx + x0 + lx, hy + ty + ly, pal["lens_tint"])
                    put_px(img, hx + x0 + 1, hy + ty + 1, pal["lens_glint"])
                for lx in range(6):
                    put_px(img, hx + x0 + lx, hy + ty, col_main)
                    put_px(img, hx + x0 + lx, hy + ty + 4, col_hi if lx in (2, 3) else col_main)
                for ly in range(1, 4):
                    put_px(img, hx + x0, hy + ty + ly, col_main)
                    put_px(img, hx + x0 + 5, hy + ty + ly, col_main)
            put_px(img, hx + 7, hy + ty + 1, col_main)
            put_px(img, hx + 8, hy + ty + 1, col_hi)
            put_px(img, hx + 0, hy + ty + 1, col_main)
            put_px(img, hx + 15, hy + ty + 1, col_main)
        elif g_style == "sunglasses":
            fcol = (26, 28, 34, 255)
            for x0 in (1, 9):
                fill_rect(img, hx + x0, hy + ty, 6, 5, fcol)
                fill_rect(img, hx + x0 + 1, hy + ty + 1, 4, 3, pal["lens_sun"])
                put_px(img, hx + x0 + 1, hy + ty + 1, (220, 228, 240, 170))
                put_px(img, hx + x0 + 2, hy + ty + 2, (200, 210, 224, 130))
            put_px(img, hx + 7, hy + ty + 1, fcol)
            put_px(img, hx + 8, hy + ty + 1, fcol)
            put_px(img, hx + 0, hy + ty + 1, fcol)
            put_px(img, hx + 15, hy + ty + 1, fcol)

        # 两侧 3D 镜腿
        if g_cfg.get("temple_arms", True):
            t_col = (34, 36, 42, 255) if g_style in ("thick_black", "sunglasses") else pal["glass_base"]
            t_hi = (66, 70, 80, 255) if g_style in ("thick_black", "sunglasses") else pal["glass_light"]
            for dx in range(8, 16):
                put_px(img, 64 + dx, 16 + ty + 1, t_hi if dx in (11, 14) else t_col)
            put_px(img, 64 + 7, 16 + ty + 2, t_col)
            put_px(img, 64 + 6, 16 + ty + 3, t_col)
            for dx in range(0, 8):
                put_px(img, 96 + dx, 16 + ty + 1, t_hi if dx in (1, 4) else t_col)
            put_px(img, 96 + 8, 16 + ty + 2, t_col)
            put_px(img, 96 + 9, 16 + ty + 3, t_col)

    # 3) 头部 3D 配饰：耳机 / 鸭舌帽
    if acc == "headphones":
        hp_body = (38, 42, 52, 255)
        hp_accent = hex_rgba(spec["palette"]["outfit_accent"])
        # 头梁（Top Hat 80,0）
        fill_rect(img, 80, 6, 16, 4, hp_body)
        fill_rect(img, 82, 7, 12, 2, hp_accent)
        # 左右耳罩（Right Hat 64,16 / Left Hat 96,16）
        for sx in (64 + 6, 96 + 5):
            fill_rect(img, sx, 16 + 0, 4, 6, hp_body)
            fill_rect(img, sx - 1, 16 + 6, 6, 6, hp_body)
            fill_rect(img, sx, 16 + 7, 4, 4, hp_accent)
    elif acc == "cap":
        cap_main = hex_rgba(spec["palette"]["outfit_primary"])
        cap_dark = (*adjust_hsv_rgb(hex_to_rgb(spec["palette"]["outfit_primary"]), val_mul=0.72), 255)
        fill_rect(img, 80, 0, 16, 16, cap_main, noise=3, seed=310)
        fill_rect(img, 80, 16, 16, 4, cap_main, noise=2, seed=311)
        fill_rect(img, 80, 19, 16, 1, cap_dark)
        fill_rect(img, 64, 16, 16, 4, cap_main, noise=2, seed=312)
        fill_rect(img, 96, 16, 16, 4, cap_main, noise=2, seed=313)
        fill_rect(img, 112, 16, 16, 4, cap_main, noise=2, seed=314)
    elif acc == "crown":
        gold = (242, 198, 56, 255)
        gold_hi = (255, 232, 122, 255)
        gold_sh = (188, 138, 28, 255)
        ruby = (224, 46, 66, 255)
        emerald = (46, 204, 113, 255)
        # 环绕四面的黄金王冠带 + 锯齿尖顶 + 宝石点缀
        for bx in (64, 80, 96, 112):
            fill_rect(img, bx, 18, 16, 2, gold)
            fill_rect(img, bx, 19, 16, 1, gold_sh)
            for dx in (0, 1, 4, 5, 7, 8, 10, 11, 14, 15):
                put_px(img, bx + dx, 17, gold_hi if dx in (4, 7, 8, 11) else gold)
            for dx in (0, 5, 7, 8, 10, 15):
                put_px(img, bx + dx, 16, gold_hi)
            put_px(img, bx + 7, 18, ruby)
            put_px(img, bx + 8, 18, ruby)
            put_px(img, bx + 3, 18, emerald)
            put_px(img, bx + 12, 18, emerald)


# ==============================================================================
# 2. 原图贴脸融合头部（支持 128x128 & 256x256 + 1px 精准对齐 3D 眼镜）
# ==============================================================================
def _draw_photo_head(img: Image.Image, src_img: Image.Image, spec: Dict[str, Any], pal: Dict[str, Any], scale: int) -> None:
    U = 8 * scale
    src = ImageOps.exif_transpose(src_img).convert("RGB")
    W, H = src.size
    nx, ny, nw, nh = spec.get("crop_box", [0.0, 0.0, 1.0, 1.0])
    x0, y0 = int(round(nx * W)), int(round(ny * H))
    x1, y1 = max(x0 + 8, int(round((nx + nw) * W))), max(y0 + 8, int(round((ny + nh) * H)))
    face_src = src.crop((x0, y0, min(W, x1), min(H, y1)))
    face_src = ImageEnhance.Contrast(face_src).enhance(1.10)
    face_src = ImageEnhance.Color(face_src).enhance(1.05)
    face_src = ImageEnhance.Sharpness(face_src).enhance(1.28)

    hair_style = spec["hair"]["style"]
    _draw_head_sides_and_back(img, pal, scale=scale, hair_style=hair_style)

    fx, fy = U, U
    hair_top = max(2, int(round(U * (0.04 if hair_style == "buzz" else 0.09))))
    chin_bot = max(1, int(round(U * 0.03)))
    face_h = U - hair_top - chin_bot
    face_resized = face_src.resize((U, face_h), Image.Resampling.LANCZOS).convert("RGBA")

    _draw_hair_rect(img, pal, fx, fy, U, hair_top + 1, seed=21)
    fill_rect(img, fx, fy + U - chin_bot - 1, U, chin_bot + 1, pal["skin_mid"], noise=2, seed=29)

    for dy in range(face_h):
        for dx in range(U):
            pr, pg, pb, _ = face_resized.getpixel((dx, dy))
            c = (pr, pg, pb, 255)
            # 清理半身照下颌左右两角漏出的冷色背景虚化像素，自然融入肤色阴影
            if dy > face_h * 0.62 and abs(dx - (U - 1) * 0.5) > U * 0.34:
                is_cool_bg = (pb > pr - 4) or (abs(pr - pal["skin_base"][0]) + abs(pg - pal["skin_base"][1]) + abs(pb - pal["skin_base"][2]) > 145)
                if is_cool_bg:
                    c = pal["skin_shade"]
            if dy == 0:
                c = lerp_rgba(img.getpixel((fx + dx, fy + hair_top)), c, 0.72)
            elif dy == face_h - 1:
                c = lerp_rgba(img.getpixel((fx + dx, fy + hair_top + dy)), c, 0.78)
            put_px(img, fx + dx, fy + hair_top + dy, c)

    # 左右脸颊与头侧无缝渐变融合
    band = max(2, U // 7)
    for dy in range(U):
        lc = img.getpixel((fx, fy + dy))
        rc = img.getpixel((fx + U - 1, fy + dy))
        for k in range(band):
            t = (1.0 - (k + 0.5) / band) * 0.78
            put_px(img, U - 1 - k, U + dy, lerp_rgba(img.getpixel((U - 1 - k, U + dy)), lc, t))
            put_px(img, 2 * U + k, U + dy, lerp_rgba(img.getpixel((2 * U + k, U + dy)), rc, t))

    if not spec["overlays"]["enable_hat"]:
        return

    # 3D Hat 外层：自然发丝 + 精准对齐的 1px 金属眼镜 + 镜腿
    hx, hy = 5 * U, U
    if spec["hair"]["hat_volume"] and hair_style != "buzz":
        for dx in range(U):
            st = hash2d(dx, 0, 88)
            blen = hair_top if st > 0.35 else max(1, hair_top - 1)
            for dy in range(blen):
                col = pal["hair_dark"] if st < 0.5 else (pal["hair_mid"] if st < 0.85 else pal["hair_hi"])
                put_px(img, hx + dx, hy + dy, col)
        for dy in range(hair_top, hair_top + max(1, U // 10)):
            put_px(img, hx, hy + dy, pal["hair_dark"])
            put_px(img, hx + U - 1, hy + dy, pal["hair_dark"])
        for dx in range(U):
            for dy in range(U):
                if hash2d(dx, dy, 99) > 0.68:
                    put_px(img, 5 * U + dx, dy, pal["hair_hi"] if hash2d(dx, dy, 100) > 0.5 else pal["hair_mid"])
        for dy in range(int(U * 0.70)):
            for dx in range(U):
                if hash2d(dx, dy, 102) > 0.72:
                    put_px(img, 7 * U + dx, U + dy, pal["hair_dark"])

    g_cfg = spec["glasses"]
    g_style = g_cfg["style"]
    if g_style != "none":
        geo = g_cfg.get("geo", {})
        l_cx = float(geo.get("l_cx", 0.16)) * U
        l_cy = hair_top + float(geo.get("l_cy", 0.35)) * face_h
        l_rad = float(geo.get("l_rad", 0.21)) * U
        r_cx = float(geo.get("r_cx", 0.75)) * U
        r_cy = hair_top + float(geo.get("r_cy", 0.40)) * face_h
        r_rad = float(geo.get("r_rad", 0.21)) * U
        by = int(round(hair_top + float(geo.get("bridge_y", 0.31)) * face_h))
        with_tint = g_cfg.get("lens_tint", True)

        rim_half = 0.52 if scale >= 4 else 0.48
        if g_style == "thick_black":
            rim_half = 0.62 if scale >= 4 else 0.54

        for dy in range(U):
            for dx in range(U):
                px_c, py_c = dx + 0.5, dy + 0.5
                if g_style in ("rect_wire", "thick_black"):
                    # 扁长矩形框更贴合真实黑框/方框眼镜比例
                    rx_w = max(2.0, l_rad * 0.96)
                    ry_h = max(1.8, l_rad * 0.56)
                    rrx_w = max(2.0, r_rad * 0.96)
                    rry_h = max(1.8, r_rad * 0.56)
                    dl = max(abs(px_c - l_cx) / rx_w, abs(py_c - l_cy) / ry_h)
                    dr = max(abs(px_c - r_cx) / rrx_w, abs(py_c - r_cy) / rry_h)
                    on_l = abs(dl - 1.0) <= (rim_half / ry_h)
                    on_r = abs(dr - 1.0) <= (rim_half / rry_h)
                    in_l, in_r = dl < 1.0 - (rim_half / ry_h), dr < 1.0 - (rim_half / rry_h)
                else:
                    dl = math.hypot(px_c - l_cx, py_c - l_cy)
                    dr = math.hypot(px_c - r_cx, py_c - r_cy)
                    on_l = abs(dl - l_rad) <= rim_half
                    on_r = abs(dr - r_rad) <= rim_half
                    in_l, in_r = dl < l_rad - rim_half, dr < r_rad - rim_half

                if on_l or on_r:
                    if g_style in ("thick_black", "sunglasses"):
                        c = (30, 32, 38, 255)
                    else:
                        ang = math.atan2(py_c - (l_cy if on_l else r_cy), px_c - (l_cx if on_l else r_cx))
                        sp = max(0.0, math.sin(ang))
                        if sp > 0.78:
                            c = lerp_rgba(pal["glass_light"], pal["glass_spec"], (sp - 0.78) / 0.22)
                        elif sp > 0.2:
                            c = lerp_rgba(pal["glass_base"], pal["glass_light"], (sp - 0.2) / 0.58)
                        else:
                            c = lerp_rgba(pal["glass_dark"], pal["glass_base"], (sp + 1.0) / 1.2)
                        if scale == 2:
                            c = (c[0], c[1], c[2], 215)
                    put_px(img, hx + dx, hy + dy, c)
                elif (in_l or in_r):
                    if g_style == "sunglasses":
                        put_px(img, hx + dx, hy + dy, pal["lens_sun"])
                    elif with_tint:
                        put_px(img, hx + dx, hy + dy, (222, 228, 186, 20))

        bx0 = int(round(l_cx + l_rad * 0.92))
        bx1 = int(round(r_cx - r_rad * 0.88))
        for dx in range(bx0, bx1 + 1):
            c = (30, 32, 38, 255) if g_style in ("thick_black", "sunglasses") else pal["glass_base"]
            put_px(img, hx + dx, hy + by, c)

        if g_cfg.get("temple_arms", True):
            t_col = (30, 32, 38, 255) if g_style in ("thick_black", "sunglasses") else pal["glass_base"]
            ry_arm = int(round(l_cy - l_rad * 0.2))
            for dx in range(U // 2, U):
                put_px(img, 4 * U + dx, U + ry_arm, t_col)
            for k in range(1, max(2, U // 10)):
                put_px(img, 4 * U + U // 2 - k, U + ry_arm + k, t_col)
            ly_arm = int(round(r_cy - r_rad * 0.2))
            for dx in range(0, U // 2):
                put_px(img, 6 * U + dx, U + ly_arm, t_col)
            for k in range(1, max(2, U // 10)):
                put_px(img, 6 * U + U // 2 + k, U + ly_arm + k, t_col)


# ==============================================================================
# 3. 64x64 官方原版标准头部（8x8 精绘面部 + 8x8 3D 眼镜外层）
# ==============================================================================
def _draw_classic_head_64(img: Image.Image, spec: Dict[str, Any], pal: Dict[str, Any]) -> None:
    fx, fy = 8, 8
    ff = spec["face_features"]
    hair_style = spec["hair"]["style"]

    face_map = [
        ["hair_dark", "hair_mid",   "hair_dark",   "hair_hi",    "hair_dark",  "hair_mid",   "hair_dark", "hair_deep"],
        ["skin_mid",  "brow_dark",  "brow_dark",   "skin_hi",    "skin_light", "brow_dark",  "brow_dark", "skin_mid"],
        ["skin_light","sclera",     "iris_dark",   "skin_hi",    "skin_light", "iris_dark",  "sclera",    "skin_warm"],
        ["skin_light","skin_light", "skin_base",   "skin_hi",    "skin_light", "skin_warm",  "skin_warm", "skin_mid"],
        ["skin_base", "skin_base",  "skin_base",   "skin_light", "skin_mid",   "skin_warm",  "skin_warm", "skin_mid"],
        ["skin_mid",  "skin_warm",  "mouth_corner","mouth_line", "mouth_line", "mouth_corner","skin_warm","skin_shade"],
        ["skin_shade","skin_mid",   "skin_warm",   "lip_lower",  "lip_lower",  "skin_warm",  "skin_mid",  "skin_shade"],
        ["skin_shade","skin_shade", "skin_mid",    "skin_shade", "skin_shade", "skin_mid",   "skin_shade","skin_shade"],
    ]
    if hair_style == "buzz":
        face_map[0][2] = face_map[0][3] = face_map[0][4] = face_map[0][5] = "hair_mid"
    elif hair_style == "long_straight":
        for dy in range(1, 8):
            face_map[dy][0] = "hair_dark"
            face_map[dy][7] = "hair_dark"

    if ff["expression"] == "happy":
        face_map[5][3] = face_map[5][4] = "sclera"
    if ff.get("blush"):
        face_map[3][1] = face_map[3][6] = "blush"

    for dy in range(8):
        for dx in range(8):
            put_px(img, fx + dx, fy + dy, pal[face_map[dy][dx]])

    _draw_head_sides_and_back(img, pal, scale=1, hair_style=hair_style)

    if not spec["overlays"]["enable_hat"]:
        return

    hx, hy = 40, 8
    if spec["hair"]["hat_volume"] and hair_style != "buzz":
        for dx in range(8):
            put_px(img, hx + dx, hy, pal["hair_dark"] if dx % 2 == 0 else pal["hair_mid"])
        put_px(img, hx + 0, hy + 1, pal["hair_dark"])
        put_px(img, hx + 7, hy + 1, pal["hair_dark"])

    g_cfg = spec["glasses"]
    g_style = g_cfg["style"]
    if g_style != "none":
        g_col = (30, 32, 38, 255) if g_style in ("thick_black", "sunglasses") else pal["glass_base"]
        g_hi = (55, 60, 70, 255) if g_style in ("thick_black", "sunglasses") else pal["glass_light"]
        put_px(img, hx + 0, hy + 2, g_col)
        put_px(img, hx + 3, hy + 2, g_col)
        put_px(img, hx + 4, hy + 2, g_hi)
        put_px(img, hx + 7, hy + 2, g_col)

        if g_style == "sunglasses":
            for lx in (1, 2, 5, 6):
                put_px(img, hx + lx, hy + 2, pal["lens_sun"])
                put_px(img, hx + lx, hy + 3, g_col)
        else:
            rim_bot = (g_hi[0], g_hi[1], g_hi[2], 220)
            for lx in (1, 2, 5, 6):
                put_px(img, hx + lx, hy + 3, rim_bot)
            if g_cfg.get("lens_tint", True):
                for lx in (1, 2, 5, 6):
                    put_px(img, hx + lx, hy + 2, (224, 230, 190, 38))

        if g_cfg.get("temple_arms", True):
            for dx in range(4, 8):
                put_px(img, 32 + dx, 10, g_col if dx % 2 == 0 else g_hi)
            put_px(img, 32 + 3, 11, g_col)
            for dx in range(0, 4):
                put_px(img, 48 + dx, 10, g_col if dx % 2 == 0 else g_hi)
            put_px(img, 48 + 4, 11, g_col)


# ==============================================================================
# 4. 服装与身体外层渲染（64x64 基准 + 自动兼容 128/256）
# ==============================================================================
def _draw_outfit_64(img: Image.Image, spec: Dict[str, Any], pal: Dict[str, Any]) -> None:
    style = spec["outfit"]["style"]
    acc = spec["outfit"].get("accessory", "none")
    body_layers = spec["overlays"]["enable_body_layers"]
    p = spec["palette"]

    prim_rgb = hex_to_rgb(p["outfit_primary"])
    acc_rgb = hex_to_rgb(p["outfit_accent"])
    shirt_rgb = hex_to_rgb(p["outfit_shirt"])
    pants_rgb = hex_to_rgb(p["pants_color"])
    shoe_rgb = hex_to_rgb(p["shoe_color"])

    if style == "hoodie":
        prim_rgb = (60, 67, 79)
        acc_rgb = (232, 230, 224)
        pants_rgb = (51, 74, 109)
        shoe_rgb = (42, 46, 54)
    elif style == "suit":
        prim_rgb = (32, 35, 42)
        acc_rgb = (138, 42, 46)
        shirt_rgb = (242, 240, 236)
        pants_rgb = (28, 31, 38)
        shoe_rgb = (24, 20, 18)
    elif style == "jacket":
        acc_rgb = adjust_hsv_rgb(prim_rgb, sat_mul=1.1, val_mul=1.45, hue_shift_deg=15)
    elif style == "steve":
        prim_rgb = (37, 154, 161)
        pants_rgb = (59, 71, 153)
        shoe_rgb = (78, 78, 84)
    elif style == "armor":
        # MC 经典钻石附魔战甲
        prim_rgb = (54, 198, 212)
        acc_rgb = (138, 245, 255)
        shirt_rgb = (28, 34, 46)
        pants_rgb = (36, 148, 164)
        shoe_rgb = (44, 182, 198)
    elif style == "hanfu":
        # 国潮新中式玄黑朱红盘扣装
        prim_rgb = (30, 32, 40)
        acc_rgb = (182, 42, 48)
        shirt_rgb = (228, 186, 94)
        pants_rgb = (24, 26, 33)
        shoe_rgb = (22, 20, 20)
    elif style == "cyber":
        # 赛博机能风衣（炭黑 + 荧光青条纹）
        prim_rgb = (26, 30, 39)
        acc_rgb = (34, 211, 238)
        shirt_rgb = (44, 50, 64)
        pants_rgb = (22, 25, 33)
        shoe_rgb = (28, 32, 42)

    top_dark = (*adjust_hsv_rgb(prim_rgb, sat_mul=1.08, val_mul=0.75), 255)
    top_base = (*prim_rgb, 255)
    top_hi = (*adjust_hsv_rgb(prim_rgb, sat_mul=0.92, val_mul=1.24), 255)
    accent = (*acc_rgb, 255)
    accent_hi = (*adjust_hsv_rgb(acc_rgb, sat_mul=0.90, val_mul=1.24), 255)
    shirt = (*shirt_rgb, 255)
    shirt_sh = (*adjust_hsv_rgb(shirt_rgb, val_mul=0.88), 255)
    pants_dark = (*adjust_hsv_rgb(pants_rgb, sat_mul=1.05, val_mul=0.76), 255)
    pants_base = (*pants_rgb, 255)
    pants_hi = (*adjust_hsv_rgb(pants_rgb, sat_mul=0.92, val_mul=1.22), 255)
    shoe = (*shoe_rgb, 255)
    sole = (224, 220, 212, 255) if style != "steve" else (54, 54, 58, 255)
    belt = (54, 38, 28, 255)
    buckle = (196, 168, 120, 255)

    # ---- Torso Base (16, 16) ----
    fill_rect(img, 20, 16, 8, 4, top_dark, noise=3, seed=201)
    fill_rect(img, 28, 16, 8, 4, pants_dark, noise=2, seed=202)
    fill_rect(img, 16, 20, 4, 12, top_dark, noise=3, seed=203)
    fill_rect(img, 20, 20, 8, 12, top_base, noise=4, seed=204)
    fill_rect(img, 28, 20, 4, 12, top_dark, noise=3, seed=205)
    fill_rect(img, 32, 20, 8, 12, top_base, noise=4, seed=206)

    if style in ("preppy", "suit"):
        for dx in range(2, 6):
            put_px(img, 20 + dx, 20, shirt)
        for dx in range(3, 5):
            put_px(img, 20 + dx, 21, shirt)
            put_px(img, 20 + dx, 22, shirt_sh)
            if style == "suit":
                put_px(img, 20 + dx, 23, shirt)
                put_px(img, 20 + dx, 24, shirt_sh)
        put_px(img, 23, 20, pal["skin_base"])
        put_px(img, 24, 20, pal["skin_mid"])
        for dy in (21, 22, 23):
            put_px(img, 23, dy, accent_hi if dy != 22 else accent)
            put_px(img, 24, dy, accent)
        if style == "suit":
            put_px(img, 23, 24, accent_hi)
            put_px(img, 26, 23, shirt)  # 胸袋方巾
        fill_rect(img, 20, 30, 8, 1, top_dark)
        fill_rect(img, 20, 31, 8, 1, belt)
        put_px(img, 23, 31, buckle)
        put_px(img, 24, 31, buckle)
        if body_layers:
            put_px(img, 22, 36, shirt)
            put_px(img, 25, 36, shirt)
            for dy in range(2, 10):
                put_px(img, 20, 36 + dy, top_hi if dy % 2 == 0 else top_base)
                put_px(img, 27, 36 + dy, top_hi if dy % 2 == 0 else top_base)
            fill_rect(img, 20, 46, 8, 1, top_dark)
            fill_rect(img, 32, 46, 8, 1, top_dark)

    elif style in ("hoodie", "auto_match", "jacket"):
        put_px(img, 23, 20, pal["skin_base"])
        put_px(img, 24, 20, pal["skin_mid"])
        put_px(img, 22, 20, shirt)
        put_px(img, 25, 20, shirt)
        if style == "jacket":
            # 中央拉链 + 内搭 T 恤
            for dy in range(1, 11):
                put_px(img, 23, 20 + dy, shirt if dy < 4 else top_dark)
                put_px(img, 24, 20 + dy, accent_hi if dy % 2 == 0 else top_dark)
            fill_rect(img, 20, 31, 8, 1, shirt)
        else:
            fill_rect(img, 21, 26, 6, 4, top_dark, noise=3, seed=210)
            fill_rect(img, 22, 27, 4, 2, top_base, noise=2, seed=211)
            fill_rect(img, 20, 31, 8, 1, shirt)
            fill_rect(img, 32, 31, 8, 1, shirt_sh)
        if body_layers:
            if style == "jacket":
                fill_rect(img, 20, 36, 3, 10, top_hi, noise=2, seed=214)
                fill_rect(img, 25, 36, 3, 10, top_hi, noise=2, seed=215)
                fill_rect(img, 32, 36, 8, 3, top_hi, noise=2, seed=216)
            else:
                for dy in (1, 2, 3, 4):
                    put_px(img, 22, 36 + dy, accent_hi if dy < 4 else accent)
                    put_px(img, 25, 36 + dy, accent_hi if dy < 4 else accent)
                fill_rect(img, 33, 36, 6, 4, top_hi, noise=3, seed=212)
                fill_rect(img, 34, 37, 4, 2, top_dark)
                fill_rect(img, 21, 43, 6, 3, top_hi, noise=2, seed=213)
                fill_rect(img, 22, 44, 4, 1, top_base)

    elif style == "armor":
        # 钻石胸甲高光与暗黑内衬 + 3D 立体护胸板
        put_px(img, 23, 20, pal["skin_base"])
        put_px(img, 24, 20, pal["skin_mid"])
        fill_rect(img, 21, 21, 6, 3, top_hi, noise=2, seed=250)
        fill_rect(img, 22, 22, 4, 2, accent, noise=2, seed=251)
        fill_rect(img, 20, 29, 8, 3, shirt, noise=2, seed=252)
        put_px(img, 23, 30, accent)
        put_px(img, 24, 30, accent)
        if body_layers:
            fill_rect(img, 20, 36, 8, 2, accent, noise=1, seed=253)
            fill_rect(img, 21, 38, 6, 5, top_hi, noise=2, seed=254)
            put_px(img, 23, 39, accent_hi)
            put_px(img, 24, 39, accent_hi)
            fill_rect(img, 32, 36, 8, 7, top_base, noise=2, seed=255)
            fill_rect(img, 34, 37, 4, 3, accent, noise=1, seed=256)

    elif style == "hanfu":
        # 国潮新中式立领对襟 + 金色盘扣 + 朱红袖/襟滚边
        put_px(img, 23, 20, pal["skin_base"])
        put_px(img, 24, 20, pal["skin_mid"])
        put_px(img, 22, 20, accent)
        put_px(img, 25, 20, accent)
        for dy in range(1, 11):
            put_px(img, 23, 20 + dy, accent)
            put_px(img, 24, 20 + dy, accent if dy in (2, 5, 8) else top_dark)
        for dy in (22, 25, 28):
            put_px(img, 22, dy, shirt)
            put_px(img, 25, dy, shirt)
        fill_rect(img, 20, 30, 8, 2, accent, noise=2, seed=260)
        put_px(img, 23, 30, shirt)
        put_px(img, 24, 30, shirt)
        if body_layers:
            for dy in range(0, 10):
                put_px(img, 20, 36 + dy, accent)
                put_px(img, 27, 36 + dy, accent)
            fill_rect(img, 21, 36, 6, 1, shirt)
            fill_rect(img, 32, 36, 8, 1, accent)
            fill_rect(img, 34, 39, 4, 4, accent, noise=2, seed=261)
            put_px(img, 35, 40, shirt)
            put_px(img, 36, 41, shirt)

    elif style == "cyber":
        # 赛博机能风衣 + 荧光青核心条纹 + 3D 立领
        put_px(img, 23, 20, pal["skin_base"])
        put_px(img, 24, 20, pal["skin_mid"])
        fill_rect(img, 22, 21, 4, 8, shirt, noise=2, seed=270)
        for dy in range(1, 11):
            put_px(img, 21, 20 + dy, accent if dy % 2 == 0 else top_hi)
            put_px(img, 26, 20 + dy, accent if dy % 2 == 0 else top_hi)
        fill_rect(img, 20, 30, 8, 1, accent)
        if body_layers:
            fill_rect(img, 20, 36, 8, 2, top_hi)
            put_px(img, 21, 37, accent_hi)
            put_px(img, 26, 37, accent_hi)
            fill_rect(img, 32, 36, 8, 2, top_hi)
            fill_rect(img, 33, 40, 6, 1, accent)
            fill_rect(img, 34, 42, 4, 1, accent_hi)

    else:  # steve
        put_px(img, 23, 20, pal["skin_base"])
        put_px(img, 24, 20, pal["skin_mid"])
        put_px(img, 23, 21, pal["skin_shade"])
        put_px(img, 24, 21, pal["skin_shade"])
        fill_rect(img, 20, 30, 8, 2, pants_base, noise=3, seed=215)
        put_px(img, 20, 30, top_base)
        put_px(img, 21, 30, top_dark)

    # 长发垂落到背部外套外层
    if body_layers and spec["hair"]["style"] == "long_straight":
        _draw_hair_rect(img, pal, 33, 36, 6, 6, seed=91)
    elif body_layers and spec["hair"]["style"] == "ponytail":
        _draw_hair_rect(img, pal, 35, 36, 2, 5, seed=92)

    # 3D 围巾配饰（Jacket Overlay）
    if body_layers and acc == "scarf":
        fill_rect(img, 20, 36, 8, 2, accent, noise=2, seed=320)
        fill_rect(img, 32, 36, 8, 2, accent, noise=2, seed=321)
        fill_rect(img, 16, 36, 4, 2, accent, noise=2, seed=322)
        fill_rect(img, 28, 36, 4, 2, accent, noise=2, seed=323)
        fill_rect(img, 24, 38, 2, 5, accent_hi, noise=2, seed=324)

    # ---- Arms ----
    for ax, ay, sx, sy in [(40, 16, 40, 32), (32, 48, 48, 48)]:
        if style == "preppy":
            fill_rect(img, ax + 4, ay, 4, 4, shirt, noise=2, seed=220)
            fill_rect(img, ax + 8, ay, 4, 4, pal["skin_mid"], noise=2, seed=221)
            fill_rect(img, ax, ay + 4, 16, 8, shirt, noise=3, seed=222)
            fill_rect(img, ax, ay + 11, 16, 1, shirt_sh)
            fill_rect(img, ax, ay + 12, 16, 4, pal["skin_base"], noise=3, seed=223)
            if body_layers:
                fill_rect(img, sx, sy + 4, 16, 2, top_base, noise=2, seed=224)
                fill_rect(img, sx, sy + 10, 16, 2, shirt_sh, noise=2, seed=225)
        elif style == "steve":
            fill_rect(img, ax + 4, ay, 4, 4, top_hi, noise=3, seed=231)
            fill_rect(img, ax + 8, ay, 4, 4, pal["skin_mid"], noise=2, seed=232)
            fill_rect(img, ax, ay + 4, 16, 4, top_base, noise=3, seed=233)
            fill_rect(img, ax, ay + 8, 16, 8, pal["skin_base"], noise=3, seed=234)
            if body_layers:
                fill_rect(img, sx, sy + 7, 16, 1, top_hi)
        elif style == "armor":
            fill_rect(img, ax + 4, ay, 4, 4, accent, noise=2, seed=280)
            fill_rect(img, ax + 8, ay, 4, 4, pal["skin_mid"], noise=2, seed=281)
            fill_rect(img, ax, ay + 4, 16, 6, top_base, noise=2, seed=282)
            fill_rect(img, ax, ay + 10, 16, 3, shirt, noise=2, seed=283)
            fill_rect(img, ax, ay + 13, 16, 3, pal["skin_base"], noise=3, seed=284)
            if body_layers:
                fill_rect(img, sx, sy + 4, 16, 4, top_hi, noise=2, seed=285)
                fill_rect(img, sx, sy + 4, 16, 1, accent)
                fill_rect(img, sx, sy + 11, 16, 2, top_hi, noise=2, seed=286)
        elif style == "hanfu":
            fill_rect(img, ax + 4, ay, 4, 4, top_base, noise=2, seed=290)
            fill_rect(img, ax + 8, ay, 4, 4, pal["skin_mid"], noise=2, seed=291)
            fill_rect(img, ax, ay + 4, 16, 9, top_base, noise=3, seed=292)
            fill_rect(img, ax, ay + 11, 16, 2, accent, noise=1, seed=293)
            fill_rect(img, ax, ay + 13, 16, 3, pal["skin_base"], noise=3, seed=294)
            if body_layers:
                fill_rect(img, sx, sy + 10, 16, 3, accent, noise=1, seed=295)
                fill_rect(img, sx, sy + 10, 16, 1, shirt)
        elif style == "cyber":
            fill_rect(img, ax + 4, ay, 4, 4, top_hi, noise=2, seed=296)
            fill_rect(img, ax + 8, ay, 4, 4, pal["skin_mid"], noise=2, seed=297)
            fill_rect(img, ax, ay + 4, 16, 9, top_base, noise=3, seed=298)
            fill_rect(img, ax, ay + 8, 16, 1, accent)
            fill_rect(img, ax, ay + 13, 16, 3, pal["skin_base"], noise=3, seed=299)
            if body_layers:
                fill_rect(img, sx, sy + 5, 16, 1, accent)
                fill_rect(img, sx, sy + 11, 16, 2, top_hi)
        else:
            sleeve_col = top_base if style != "jacket" else top_dark
            fill_rect(img, ax + 4, ay, 4, 4, top_hi, noise=3, seed=226)
            fill_rect(img, ax + 8, ay, 4, 4, pal["skin_mid"], noise=2, seed=227)
            fill_rect(img, ax, ay + 4, 16, 9, sleeve_col, noise=3, seed=228)
            fill_rect(img, ax, ay + 12, 16, 1, shirt if style == "suit" else top_dark)
            fill_rect(img, ax, ay + 13, 16, 3, pal["skin_base"], noise=3, seed=229)
            if body_layers:
                fill_rect(img, sx, sy + 11, 16, 2, top_hi, noise=2, seed=230)

    # ---- Legs ----
    for lx, ly, px, py in [(0, 16, 0, 32), (16, 48, 0, 48)]:
        fill_rect(img, lx + 4, ly, 4, 4, pants_dark, noise=2, seed=240)
        fill_rect(img, lx + 8, ly, 4, 4, shoe, noise=2, seed=241)
        fill_rect(img, lx, ly + 4, 16, 9, pants_base, noise=3, seed=242)
        fill_rect(img, lx + 5, ly + 5, 2, 4, pants_hi, noise=2, seed=243)
        fill_rect(img, lx, ly + 13, 16, 2, shoe, noise=2, seed=244)
        fill_rect(img, lx, ly + 15, 16, 1, sole, noise=2, seed=245)
        if style in ("hoodie", "auto_match", "jacket"):
            put_px(img, lx + 5, ly + 13, sole)
            put_px(img, lx + 6, ly + 13, sole)
        if body_layers:
            fill_rect(img, px, py + 12, 16, 1, pants_hi, noise=2, seed=246)
            fill_rect(img, px, py + 14, 16, 1, shoe, noise=2, seed=247)


def generate_skin(spec: Dict[str, Any], source_image: Optional[Image.Image] = None) -> Image.Image:
    """
    核心生成函数：根据 SkinSpec（与可选原图）生成精确的 64×64 / 128×128 / 256×256 RGBA 皮肤图。
    """
    cfg = merge_spec(spec)
    pal = _build_palette(cfg)
    res = int(cfg.get("resolution", "128"))
    if res not in (64, 128, 256):
        res = 128
    face_mode = cfg.get("face_mode", "crafted")
    if face_mode == "photo" and source_image is None:
        face_mode = "crafted"

    # 先在 64x64 基准绘制服饰，再按需最近邻缩放到目标分辨率，确保像素风锐利
    base64 = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    _draw_outfit_64(base64, cfg, pal)

    if res == 64:
        if face_mode == "photo" and source_image is not None:
            _draw_photo_head(base64, source_image, cfg, pal, scale=1)
        else:
            _draw_classic_head_64(base64, cfg, pal)
        return base64

    img = base64.resize((res, res), Image.Resampling.NEAREST)
    if face_mode == "photo" and source_image is not None:
        _draw_photo_head(img, source_image, cfg, pal, scale=res // 64)
    else:
        if res == 128:
            _draw_crafted_head_128(img, cfg, pal)
        else:
            # 256 精绘版：先画 128 精绘头再最近邻无损放大至 256 保持像素风锐度
            tmp128 = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
            _draw_crafted_head_128(tmp128, cfg, pal)
            head_up = tmp128.crop((0, 0, 128, 32)).resize((256, 64), Image.Resampling.NEAREST)
            img.paste(head_up, (0, 0))
    return img
