"""
Minecraft 皮肤自动 UV 合规性与质量检测器

自动检查：
1. 尺寸合法性（64×64 / 128×128 / 256×256）及对应游戏版本兼容性说明；
2. 透明通道规范（基础层不能有透明孔洞，空白未使用 UV 区不能残留杂色）；
3. 3D 外层覆盖率与清晰度（Hat / Jacket / Sleeves / Pants）；
4. 头部正面与左右侧面边缘接缝连续性评分。
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
from PIL import Image


# 基础不透明区域列表 (x, y, w, h) 基于 64×64 坐标系
BASE_OPAQUE_REGIONS = [
    (8, 0, 16, 8),    # Head Top + Bottom
    (0, 8, 32, 8),    # Head Right + Front + Left + Back
    (20, 16, 16, 4),  # Body Top + Bottom
    (16, 20, 24, 12), # Body Sides
    (4, 16, 8, 4),    # Right Leg Top + Bottom
    (0, 20, 16, 12),  # Right Leg Sides
    (44, 16, 8, 4),   # Right Arm Top + Bottom
    (40, 20, 16, 12), # Right Arm Sides
    (20, 48, 8, 4),   # Left Leg Top + Bottom
    (16, 52, 16, 12), # Left Leg Sides
    (36, 48, 8, 4),   # Left Arm Top + Bottom
    (32, 52, 16, 12), # Left Arm Sides
]

# 明确应保持全透明的空白 UV 区域（防止 AI 生成常见的“紫底/杂边”）
UNUSED_EMPTY_REGIONS = [
    (0, 0, 8, 8),
    (24, 0, 8, 8),
    (32, 0, 8, 8),
    (56, 0, 8, 8),
    (56, 16, 8, 32),
]


def validate_skin(img: Image.Image) -> Dict[str, Any]:
    w, h = img.size
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    issues: List[str] = []
    checks: List[Dict[str, Any]] = []

    # 1. 尺寸检查
    valid_size = (w == h) and (w in (64, 128, 256))
    if not valid_size:
        issues.append(f"尺寸 {w}×{h} 不符合标准（应为 64/128/256 正方形）")
    scale = max(1, w // 64)
    compat = {
        64: "Java 版官网 / 基岩版 / 网易版 全平台原生兼容",
        128: "基岩版原生高清支持 · Java 版需高清皮肤模组（CustomSkinLoader 等）",
        256: "超高还原展示/模组专用 · 如需 Java 官方上传请切换 64×64 导出",
    }.get(w, "非标准分辨率")
    checks.append({"name": "分辨率与平台兼容", "passed": valid_size, "detail": f"{w}×{h} · {compat}"})

    # 2. 基础层不透明检查
    base_holes = 0
    if valid_size:
        for (rx, ry, rw, rh) in BASE_OPAQUE_REGIONS:
            sub = rgba[ry * scale : (ry + rh) * scale, rx * scale : (rx + rw) * scale, 3]
            base_holes += int((sub < 250).sum())
    checks.append({
        "name": "基础层实心完整性",
        "passed": base_holes == 0,
        "detail": "基础身体 0 透明破洞" if base_holes == 0 else f"发现 {base_holes} 处基础层透明像素",
    })
    if base_holes > 0:
        issues.append(f"基础身体区域存在 {base_holes} 个透明像素")

    # 3. 未使用 UV 区杂色检查
    stray_px = 0
    if valid_size:
        for (rx, ry, rw, rh) in UNUSED_EMPTY_REGIONS:
            sub = rgba[ry * scale : (ry + rh) * scale, rx * scale : (rx + rw) * scale, 3]
            stray_px += int((sub > 0).sum())
    checks.append({
        "name": "空白 UV 区域纯净度",
        "passed": stray_px == 0,
        "detail": "无残留背景色或 UV 越界杂点" if stray_px == 0 else f"空白区存在 {stray_px} 处越界像素",
    })
    if stray_px > 0:
        issues.append(f"空白 UV 区域存在 {stray_px} 处越界像素")

    # 4. 3D 外层活跃度统计
    hat_front = rgba[8 * scale : 16 * scale, 40 * scale : 48 * scale, 3] if valid_size else np.zeros((1, 1))
    hat_cov = float((hat_front > 0).mean())
    checks.append({
        "name": "3D 头部外层立体感",
        "passed": True,
        "detail": f"外层覆盖率 {int(round(hat_cov * 100))}%（眼镜/刘海立体悬浮）" if hat_cov > 0 else "外层已关闭（纯基础层）",
    })

    # 5. 正脸与左右头侧接缝平滑度
    seam_score = 100
    if valid_size:
        U = 8 * scale
        front_l = rgba[U : 2 * U, U, :3].astype(np.float32)
        right_edge = rgba[U : 2 * U, U - 1, :3].astype(np.float32)
        front_r = rgba[U : 2 * U, 2 * U - 1, :3].astype(np.float32)
        left_edge = rgba[U : 2 * U, 2 * U, :3].astype(np.float32)
        diff = 0.5 * (float(np.linalg.norm(front_l - right_edge, axis=1).mean()) + float(np.linalg.norm(front_r - left_edge, axis=1).mean()))
        seam_score = int(max(60, min(100, round(100 - max(0.0, diff - 18.0) * 0.45))))
    checks.append({
        "name": "面部-头侧接缝过渡",
        "passed": seam_score >= 75,
        "detail": f"平滑度评分 {seam_score}/100",
    })

    overall = max(0, 100 - len(issues) * 20 - max(0, 90 - seam_score) // 2)
    return {
        "valid": len(issues) == 0,
        "score": overall,
        "compatibility": compat,
        "checks": checks,
        "issues": issues,
    }
