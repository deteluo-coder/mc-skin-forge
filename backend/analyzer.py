"""
纯本地人像视觉解析与特征提取引擎（零外部 AI API、纯 CPU 毫秒级运行）

核心管线：
1. 智能人脸定位（OpenCV 多级联检测优先 + YCbCr/HSV 肤色连通域与紧密特写自适应兜底）
2. 五官区域与眉形/眼型/鼻梁/唇部定位（OpenCV 眼部检测 + 亮度/色度投影轮廓精修）
3. 眼镜智能识别器（鼻梁横桥梯度 + 眼下脸颊高频边缘弧线 + 圆框/方框/粗框/墨镜分类 + 镜圈几何拟合）
4. 真实人像肤色/眉发/服装聚类取色（自动构造色相偏移像素色阶）
5. 输出完整可编辑的 SkinSpec JSON + 诊断信息
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

try:
    import cv2  # type: ignore

    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def lerp_rgb(c1: Tuple[float, float, float], c2: Tuple[float, float, float], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))  # type: ignore


def adjust_hsv_rgb(rgb: Tuple[int, int, int], sat_mul: float = 1.0, val_mul: float = 1.0, hue_shift_deg: float = 0.0) -> Tuple[int, int, int]:
    """对 RGB 颜色进行温和的色相/饱和度/明度偏移，用于生成像素画风色阶。"""
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    df = mx - mn
    if df == 0:
        h = 0.0
    elif mx == r:
        h = (60 * ((g - b) / df) + 360) % 360
    elif mx == g:
        h = (60 * ((b - r) / df) + 120) % 360
    else:
        h = (60 * ((r - g) / df) + 240) % 360
    s = 0.0 if mx == 0 else df / mx
    v = mx

    h = (h + hue_shift_deg) % 360
    s = max(0.0, min(1.0, s * sat_mul))
    v = max(0.0, min(1.0, v * val_mul))

    c = v * s
    x = c * (1 - abs((h / 60.0) % 2 - 1))
    m = v - c
    if h < 60:
        rp, gp, bp = c, x, 0
    elif h < 120:
        rp, gp, bp = x, c, 0
    elif h < 180:
        rp, gp, bp = 0, c, x
    elif h < 240:
        rp, gp, bp = 0, x, c
    elif h < 300:
        rp, gp, bp = x, 0, c
    else:
        rp, gp, bp = c, 0, x
    return (int(round((rp + m) * 255)), int(round((gp + m) * 255)), int(round((bp + m) * 255)))


def compute_skin_mask(rgb_arr: np.ndarray) -> np.ndarray:
    """结合 YCbCr 与暖色域阈值计算鲁棒的人像皮肤掩码（兼容暖黄室内光与强高光）。"""
    r = rgb_arr[:, :, 0].astype(np.float32)
    g = rgb_arr[:, :, 1].astype(np.float32)
    b = rgb_arr[:, :, 2].astype(np.float32)

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

    # 宽松但干净的皮肤色域（覆盖亚洲/欧美/深肤色与暖光高光）
    mask_ycbcr = (cb >= 74) & (cb <= 132) & (cr >= 129) & (cr <= 178) & (y >= 42)
    # 强暖光过曝面部高光补充（如鼻梁、额头亮区）
    mask_bright = (y >= 170) & (r >= g - 12) & (r >= b - 10) & (np.abs(r - b) <= 65)
    return mask_ycbcr | mask_bright


def _load_haar(name: str):
    if not HAS_CV2:
        return None
    try:
        path = cv2.data.haarcascades + name
        clf = cv2.CascadeClassifier(path)
        return clf if not clf.empty() else None
    except Exception:
        return None


def detect_face_region(img: Image.Image, manual_crop: Optional[List[float]] = None) -> Dict[str, Any]:
    """
    定位人像中的人脸正方形裁切框 [nx, ny, nw, nh]（归一化 0~1），并判定景别：
    - closeup: 紧密人脸特写（人脸占宽 >= 62%）
    - portrait: 半身/大头照（24% ~ 62%）
    - fullbody: 远景/全身照（< 24%）
    """
    W, H = img.size
    if manual_crop and len(manual_crop) == 4:
        nx, ny, nw, nh = [float(v) for v in manual_crop]
        nx = max(0.0, min(0.95, nx))
        ny = max(0.0, min(0.95, ny))
        nw = max(0.05, min(1.0 - nx, nw))
        nh = max(0.05, min(1.0 - ny, nh))
        framing = "closeup" if nw >= 0.62 else ("portrait" if nw >= 0.24 else "fullbody")
        return {
            "crop_box": [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)],
            "framing": framing,
            "method": "manual_crop",
            "confidence": 1.0,
        }

    # 缩放到最大边 640 以提速
    scale = min(1.0, 640.0 / max(W, H))
    sw, sh = max(32, int(round(W * scale))), max(32, int(round(H * scale)))
    small = img.resize((sw, sh), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.uint8)
    skin_mask = compute_skin_mask(arr)
    skin_ratio_all = float(skin_mask.mean())

    # 1) OpenCV Haar 人脸检测（优先）
    best_box = None
    best_score = -1.0
    method = "center_fallback"
    conf = 0.55

    if HAS_CV2:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        for cname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            clf = _load_haar(cname)
            if clf is None:
                continue
            min_sz = max(32, int(min(sw, sh) * 0.12))
            for g_img, mn in ((gray, 3), (gray_eq, 3)):
                faces = clf.detectMultiScale(g_img, scaleFactor=1.06, minNeighbors=mn, minSize=(min_sz, min_sz))
                for (fx, fy, fw, fh) in faces:
                    cx = (fx + fw * 0.5) / sw
                    cy = (fy + fh * 0.5) / sh
                    center_w = 1.0 - 0.55 * math.hypot(cx - 0.5, cy - 0.42)
                    area_r = (fw * fh) / float(sw * sh)
                    box_skin = float(skin_mask[fy : fy + fh, fx : fx + fw].mean())
                    score = area_r * max(0.2, center_w) * (0.4 + box_skin)
                    if box_skin > 0.16 and score > best_score:
                        best_score = score
                        best_box = (fx, fy, fw, fh)
                if best_box is not None:
                    break
            if best_box is not None:
                method = "opencv_haar"
                conf = min(0.96, 0.78 + best_score * 1.2)
                break

    # 2) 检测是否为紧密特写照片（Haar 常漏检占满画面的大头特写！）
    aspect = sw / float(sh)
    central_skin = float(skin_mask[int(sh * 0.1) : int(sh * 0.9), int(sw * 0.1) : int(sw * 0.9)].mean())
    if best_box is None and central_skin >= 0.46 and 0.68 <= aspect <= 1.45:
        # 画面几乎全是人脸特写：居中取最大正方形
        side = min(sw, sh)
        fx = (sw - side) // 2
        fy = (sh - side) // 2
        best_box = (fx, fy, side, side)
        method = "closeup_skin_heuristic"
        conf = 0.88

    # 3) 若仍未检测到，使用肤色最大连通域定位头部区域
    if best_box is None:
        cleaned = ndimage.binary_opening(skin_mask, structure=np.ones((5, 5)))
        cleaned = ndimage.binary_closing(cleaned, structure=np.ones((9, 9)))
        labeled, num = ndimage.label(cleaned)
        if num > 0:
            best_comp_score = -1.0
            for idx in range(1, num + 1):
                ys, xs = np.where(labeled == idx)
                if len(xs) < sw * sh * 0.015:
                    continue
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                bw, bh = x1 - x0 + 1, y1 - y0 + 1
                # 人脸一般位于画面中上部
                cy = (y0 + bh * 0.5) / sh
                cx = (x0 + bw * 0.5) / sw
                sc = (len(xs) / float(sw * sh)) * (1.2 - 0.5 * abs(cx - 0.5) - 0.6 * max(0.0, cy - 0.55))
                if sc > best_comp_score:
                    best_comp_score = sc
                    # 贴合面部椭圆内切框，避免把左右背景虚化带进 256×256 贴脸方框
                    side = min(int(min(bw, bh) * 0.84), min(sw, sh))
                    cx_px = (x0 + x1) * 0.5
                    cy_px = y0 + bh * 0.46
                    fx = int(max(0, min(sw - side, cx_px - side * 0.5)))
                    fy = int(max(0, min(sh - side, cy_px - side * 0.5)))
                    best_box = (fx, fy, side, side)
            if best_box is not None:
                method = "skin_connected_component"
                conf = 0.72

    if best_box is None:
        side = int(min(sw, sh) * 0.75)
        best_box = ((sw - side) // 2, int((sh - side) * 0.35), side, side)
        method = "center_fallback"
        conf = 0.45

    fx, fy, fw, fh = best_box
    # Haar 人脸框默认带些许左右外沿，内收 8% 让贴脸模式满屏五官无背景露边
    if method == "opencv_haar":
        side = max(24, int(min(fw, fh) * 0.90))
        cx_px = fx + fw * 0.5
        cy_px = fy + fh * 0.50
        fx = int(max(0, min(sw - side, cx_px - side * 0.5)))
        fy = int(max(0, min(sh - side, cy_px - side * 0.5)))
        fw = fh = side

    nx, ny, nw, nh = fx / sw, fy / sh, fw / sw, fh / sh
    framing = "closeup" if (nw >= 0.62 or (skin_ratio_all >= 0.55 and nw >= 0.52)) else ("portrait" if nw >= 0.24 else "fullbody")

    return {
        "crop_box": [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)],
        "framing": framing,
        "method": method,
        "confidence": round(conf, 2),
    }


def locate_facial_landmarks(face_arr: np.ndarray) -> Dict[str, Any]:
    """在 256×256 人脸正方形内定位双眼、眉毛高度/不对称度、鼻尖与嘴部位置。"""
    H, W, _ = face_arr.shape
    gray = (0.299 * face_arr[:, :, 0] + 0.587 * face_arr[:, :, 1] + 0.114 * face_arr[:, :, 2]).astype(np.float32)

    # 默认解剖学比例
    eye_l = [0.27, 0.34]
    eye_r = [0.73, 0.34]
    eyes_detected = False

    # 1) 尝试 OpenCV 眼镜兼容眼部检测
    if HAS_CV2:
        g8 = np.clip(gray, 0, 255).astype(np.uint8)
        upper = g8[int(H * 0.12) : int(H * 0.58), :]
        for cname in ("haarcascade_eye_tree_eyeglasses.xml", "haarcascade_eye.xml"):
            clf = _load_haar(cname)
            if clf is None:
                continue
            eyes = clf.detectMultiScale(upper, scaleFactor=1.08, minNeighbors=3, minSize=(22, 18))
            lefts, rights = [], []
            for (ex, ey, ew, eh) in eyes:
                ecx = (ex + ew * 0.5) / W
                ecy = (ey + int(H * 0.12) + eh * 0.5) / H
                if 0.08 <= ecx <= 0.46 and 0.16 <= ecy <= 0.52:
                    lefts.append((ecx, ecy, ew * eh))
                elif 0.54 <= ecx <= 0.92 and 0.16 <= ecy <= 0.52:
                    rights.append((ecx, ecy, ew * eh))
            if lefts and rights:
                lefts.sort(key=lambda t: t[2], reverse=True)
                rights.sort(key=lambda t: t[2], reverse=True)
                lx, ly, _ = lefts[0]
                rx, ry, _ = rights[0]
                if abs(ly - ry) < 0.15 and 0.24 <= (rx - lx) <= 0.78:
                    eye_l = [round(lx, 3), round(ly, 3)]
                    eye_r = [round(rx, 3), round(ry, 3)]
                    eyes_detected = True
                    break

    # 2) 若未检出双眼，用水平暗谷与水平梯度 + 解剖学先验权重联合定位眼带
    if not eyes_detected:
        gx = np.abs(ndimage.sobel(gray, axis=1))
        gy = np.abs(ndimage.sobel(gray, axis=0))
        y0, y1 = int(H * 0.20), int(H * 0.44)
        dark_score = (255.0 - gray) * 0.65 + (gx + gy) * 0.35

        def pick_eye(x0_f: float, x1_f: float, prior_x: float) -> Tuple[float, float]:
            ax0, ax1 = int(W * x0_f), int(W * x1_f)
            roi = ndimage.gaussian_filter(dark_score[y0:y1, ax0:ax1], sigma=4)
            # 轻度高斯位置先验，避免吸附到太阳穴或眼镜外框铰链
            xs_grid = np.linspace(x0_f, x1_f, roi.shape[1])[None, :]
            prior = np.exp(-((xs_grid - prior_x) ** 2) / (2 * 0.11 ** 2))
            yi, xi = np.unravel_index(np.argmax(roi * prior), roi.shape)
            return float(round((ax0 + int(xi)) / W, 3)), float(round((y0 + int(yi)) / H, 3))

        elx, ely = pick_eye(0.12, 0.42, 0.25)
        erx, ery = pick_eye(0.58, 0.88, 0.74)
        eye_l = [elx, ely]
        eye_r = [erx, ery]

    eye_mid_y = 0.5 * (eye_l[1] + eye_r[1])

    # 3) 眉毛定位：在每只眼睛上方 0.08..0.22 区域找最暗水平带
    def find_brow_y(ex: float, ey: float) -> float:
        by0 = max(2, int((ey - 0.22) * H))
        by1 = max(by0 + 4, int((ey - 0.06) * H))
        bx0 = max(2, int((ex - 0.12) * W))
        bx1 = min(W - 2, int((ex + 0.12) * W))
        prof = gray[by0:by1, bx0:bx1].mean(axis=1)
        idx = int(np.argmin(prof))
        return round((by0 + idx) / H, 3)

    brow_ly = find_brow_y(eye_l[0], eye_l[1])
    brow_ry = find_brow_y(eye_r[0], eye_r[1])
    brow_tilt = round(brow_ly - brow_ry, 3)  # < 0 说明左眉（画面左侧）略高

    # 4) 嘴部定位：利用 YCbCr 中高 Cr（红唇）+ 水平边缘在下部 [0.68..0.94] 搜索
    r = face_arr[:, :, 0].astype(np.float32)
    g = face_arr[:, :, 1].astype(np.float32)
    b = face_arr[:, :, 2].astype(np.float32)
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    gy_abs = np.abs(ndimage.sobel(gray, axis=0))
    my0, my1 = int(H * 0.68), int(H * 0.94)
    mx0, mx1 = int(W * 0.22), int(W * 0.78)
    mouth_map = (cr[my0:my1, mx0:mx1] - np.median(cr[my0:my1, mx0:mx1])) * 2.2 + gy_abs[my0:my1, mx0:mx1] * 0.35
    mouth_prof = mouth_map.mean(axis=1)
    mouth_y = round((my0 + int(np.argmax(mouth_prof))) / H, 3)

    # 判断嘴型情绪（嘴唇亮度差：露齿笑会很亮，抿嘴平静则较暗平滑）
    m_row = int(mouth_y * H)
    m_patch = face_arr[max(0, m_row - 6) : min(H, m_row + 7), int(W * 0.32) : int(W * 0.68)]
    m_sat = (m_patch.max(axis=2).astype(np.float32) - m_patch.min(axis=2).astype(np.float32)) / np.maximum(1.0, m_patch.max(axis=2))
    teeth_ratio = float(((m_patch.mean(axis=2) > 195) & (m_sat < 0.16)).mean()) if m_patch.size else 0.0
    expression = "happy" if teeth_ratio > 0.14 else "calm"

    return {
        "eye_l": eye_l,
        "eye_r": eye_r,
        "eye_mid_y": round(eye_mid_y, 3),
        "brow_ly": brow_ly,
        "brow_ry": brow_ry,
        "brow_tilt": brow_tilt,
        "mouth_y": mouth_y,
        "expression": expression,
        "eyes_detected": eyes_detected,
    }


def detect_glasses(face_arr: np.ndarray, lm: Dict[str, Any]) -> Dict[str, Any]:
    """
    纯 CV 眼镜检测与镜框分类器（绝对亮度梯度标定 + 方向性鼻梁横桥检测 + 圆弧/方角几何判别）：
    1. 无眼镜时鼻梁为竖直阴影（|gx| >= |gy|），戴眼镜时鼻梁横桥产生明显的水平暗线（|gy| 显著大于 |gx|）；
    2. 眼下脸颊无眼镜时极其平滑，戴眼镜时出现清晰的圆形弧线或方形下框边缘；
    3. 对比圆弧法向梯度与方形下角梯度，准确区分 round_wire / rect_wire / thick_black / sunglasses / none。
    """
    H, W, _ = face_arr.shape
    gray = (0.299 * face_arr[:, :, 0] + 0.587 * face_arr[:, :, 1] + 0.114 * face_arr[:, :, 2]).astype(np.float32)
    # 绝对梯度尺度归一化（Sobel 核增益约 4，约 28 灰度阶跳变对应 1.0），避免光滑图除零爆炸
    gx = ndimage.sobel(gray, axis=1) / 112.0
    gy = ndimage.sobel(gray, axis=0) / 112.0
    grad = np.hypot(gx, gy)

    lx, ly = float(lm["eye_l"][0]), float(lm["eye_l"][1])
    rx, ry = float(lm["eye_r"][0]), float(lm["eye_r"][1])
    ey = float(lm["eye_mid_y"])
    ipd = max(0.28, rx - lx)

    # 1) 方向性鼻梁横桥检测：只计算水平边缘净超额 max(0, |gy| - 0.65*|gx|)
    bx0 = int(max(2, (lx + ipd * 0.28) * W))
    bx1 = int(min(W - 2, (rx - ipd * 0.28) * W))
    by0 = int(max(2, (ey - 0.07) * H))
    by1 = int(min(H - 2, (ey + 0.08) * H))
    if by1 > by0 and bx1 > bx0:
        b_gy = np.abs(gy[by0:by1, bx0:bx1])
        b_gx = np.abs(gx[by0:by1, bx0:bx1])
        horiz_excess = np.maximum(0.0, b_gy - 0.65 * b_gx)
        row_scores = horiz_excess.mean(axis=1)
        bridge_score = float(min(1.5, row_scores.max()))
        bridge_best_y = float((by0 + int(np.argmax(row_scores))) / H)
    else:
        bridge_score = 0.0
        bridge_best_y = ey

    # 2) 搜索左右眼下缘圆弧最佳拟合（按径向法线投影，只响应真正的圆弧边缘！）
    def best_circle_score(ecx: float, ecy: float) -> Tuple[float, float, float, float, List[Tuple[int, int]]]:
        best_s = 0.0
        best_geo = (ecx, ecy + 0.06, min(0.23, ipd * 0.42))
        best_pts: List[Tuple[int, int]] = []
        for dy_off in (0.04, 0.075, 0.105):
            for r_fac in (0.34, 0.40, 0.45):
                rad = float(max(0.14, min(0.24, ipd * r_fac)))
                ccx, ccy = ecx, ecy + dy_off
                vals = []
                pts = []
                # 采样 20°~160° 下半圆弧，计算沿圆径向的边缘投影 |gx*cos + gy*sin|
                for deg in range(20, 161, 7):
                    ang = math.radians(deg)
                    ca, sa = math.cos(ang), math.sin(ang)
                    px = int(round((ccx + rad * ca) * W))
                    py = int(round((ccy + rad * sa) * H))
                    if 2 <= px < W - 2 and 2 <= py < H - 2:
                        rad_g = np.abs(gx[py - 1 : py + 2, px - 1 : px + 2] * ca + gy[py - 1 : py + 2, px - 1 : px + 2] * sa)
                        vals.append(float(rad_g.max()))
                        pts.append((px, py))
                if len(vals) >= 8:
                    vals_sorted = sorted(vals, reverse=True)
                    sc = float(np.mean(vals_sorted[: max(6, int(len(vals_sorted) * 0.65))]))
                    if sc > best_s:
                        best_s = sc
                        best_geo = (ccx, ccy, rad)
                        best_pts = pts
        return best_s, float(best_geo[0]), float(best_geo[1]), float(best_geo[2]), best_pts

    lc_s, l_cx, l_cy, l_rad, l_pts = best_circle_score(lx, ly)
    rc_s, r_cx, r_cy, r_rad, r_pts = best_circle_score(rx, ry)
    circle_score = float(0.5 * (lc_s + rc_s))

    # 3) 方形镜框外角特征评分：方框在 (±0.92*rad, +0.78*rad) 拐角处仍有强边缘，而圆框在该处为空白皮肤
    corner_vals = []
    for (ccx, ccy, rad) in ((l_cx, l_cy, l_rad), (r_cx, r_cy, r_rad)):
        for sx in (-0.92, 0.92):
            px = int(round((ccx + sx * rad) * W))
            py = int(round((ccy + 0.78 * rad) * H))
            if 3 <= px < W - 3 and 3 <= py < H - 3:
                corner_vals.append(float(grad[py - 2 : py + 3, px - 2 : px + 3].max()))
    rect_corner_score = float(np.mean(corner_vals)) if corner_vals else 0.0

    # 4) 脸颊/额头基准光滑度
    forehead_g = float(grad[int(H * 0.04) : int(H * 0.14), int(W * 0.36) : int(W * 0.64)].mean())
    cheek_mid_g = float(grad[int(H * 0.64) : int(H * 0.74), int(W * 0.14) : int(W * 0.28)].mean())
    baseline_g = float(max(0.05, min(0.35, 0.5 * (forehead_g + cheek_mid_g))))

    # 5) 墨镜检测：真实墨镜镜片内部整体极暗（连 75% 高分位也 < 额头亮度的 38%），避免把黑框普通眼镜+浓眉误判为墨镜
    forehead_luma = float(gray[int(H * 0.05) : int(H * 0.18), int(W * 0.35) : int(W * 0.65)].mean()) + 1e-5
    ll_roi = gray[int(max(0, (ly - 0.03) * H)) : int(min(H, (ly + 0.09) * H)), int(max(0, (lx - 0.08) * W)) : int(min(W, (lx + 0.08) * W))]
    rl_roi = gray[int(max(0, (ry - 0.03) * H)) : int(min(H, (ry + 0.09) * H)), int(max(0, (rx - 0.08) * W)) : int(min(W, (rx + 0.08) * W))]
    lens_dark_ratio = float(0.5 * (float(np.percentile(ll_roi, 75)) + float(np.percentile(rl_roi, 75))) / forehead_luma) if (ll_roi.size and rl_roi.size) else 1.0

    # 综合眼镜置信度：必须同时具备一定鼻梁横桥信号 OR 显著眼下镜框弧线
    rim_contrast = max(0.0, circle_score - baseline_g * 1.15)
    glasses_conf = float(min(0.98, max(0.0, 0.70 * bridge_score + 0.85 * rim_contrast)))
    if bridge_score < 0.12 and rim_contrast < 0.28:
        glasses_conf *= 0.45

    # 采样镜框颜色
    rim_colors = []
    for (px, py) in (l_pts + r_pts):
        if grad[py, px] > max(0.22, baseline_g * 1.6):
            patch = face_arr[py - 1 : py + 2, px - 1 : px + 2].reshape(-1, 3)
            rim_colors.append(patch[int(np.argmin(patch.mean(axis=1)))])
    if rim_colors:
        rim_arr = np.array(rim_colors, dtype=np.float32)
        frame_rgb = tuple(int(round(v)) for v in np.percentile(rim_arr, 32, axis=0))
    else:
        frame_rgb = (118, 94, 72)

    frame_luma = 0.299 * frame_rgb[0] + 0.587 * frame_rgb[1] + 0.114 * frame_rgb[2]

    if lens_dark_ratio < 0.36 and (bridge_score >= 0.20 or rim_contrast >= 0.20):
        style = "sunglasses"
        glasses_conf = max(glasses_conf, 0.90)
        frame_rgb = (34, 36, 42)
    elif glasses_conf >= 0.42:
        if frame_luma < 56 and bridge_score > 0.55 and rect_corner_score > 0.48:
            style = "thick_black"
        elif rect_corner_score > circle_score * 1.08:
            style = "rect_wire"
        else:
            style = "round_wire"
    else:
        style = "none"

    return {
        "style": style,
        "confidence": float(round(glasses_conf, 2)),
        "bridge_score": float(round(bridge_score, 2)),
        "circle_score": float(round(circle_score, 2)),
        "rect_score": float(round(rect_corner_score, 2)),
        "frame_color": rgb_to_hex(frame_rgb),
        "lens_tint": style in ("round_wire", "rect_wire", "sunglasses"),
        "temple_arms": style != "none",
        "geo": {
            "l_cx": float(round(l_cx, 3)),
            "l_cy": float(round(l_cy, 3)),
            "l_rad": float(round(l_rad, 3)),
            "r_cx": float(round(r_cx, 3)),
            "r_cy": float(round(r_cy, 3)),
            "r_rad": float(round(r_rad, 3)),
            "bridge_y": float(round(bridge_best_y, 3)),
        },
    }


def extract_palettes(full_img: Image.Image, face_arr: np.ndarray, crop_box: List[float], framing: str, lm: Dict[str, Any], glasses_info: Dict[str, Any]) -> Dict[str, Any]:
    """从人脸区域、发际线上方、下颌下方衣着区域自动采样真实协调色板。"""
    H, W, _ = face_arr.shape
    skin_mask = compute_skin_mask(face_arr)
    gray = (0.299 * face_arr[:, :, 0] + 0.587 * face_arr[:, :, 1] + 0.114 * face_arr[:, :, 2]).astype(np.float32)

    # 1) 肤色阶梯采样（仅采样脸颊、额头、下颌内干净皮肤像素，避开眼眉嘴）
    valid = skin_mask.copy()
    ey = lm["eye_mid_y"]
    valid[int(max(0, (ey - 0.10) * H)) : int(min(H, (ey + 0.08) * H)), :] = False
    valid[int(max(0, (lm["mouth_y"] - 0.05) * H)) : int(min(H, (lm["mouth_y"] + 0.06) * H)), int(W * 0.25) : int(W * 0.75)] = False
    skin_px = face_arr[valid]
    if len(skin_px) < 80:
        skin_px = face_arr[int(H * 0.45) : int(H * 0.72), int(W * 0.15) : int(W * 0.85)].reshape(-1, 3)

    lumas = 0.299 * skin_px[:, 0] + 0.587 * skin_px[:, 1] + 0.114 * skin_px[:, 2]
    order = np.argsort(lumas)
    skin_sorted = skin_px[order]
    n = len(skin_sorted)

    def pct_rgb(p: float) -> Tuple[int, int, int]:
        idx = max(0, min(n - 1, int(n * p)))
        win = skin_sorted[max(0, idx - max(1, n // 40)) : min(n, idx + max(1, n // 40) + 1)]
        return tuple(int(round(v)) for v in np.median(win, axis=0))  # type: ignore

    raw_hi = pct_rgb(0.88)
    raw_light = pct_rgb(0.70)
    raw_base = pct_rgb(0.50)
    raw_mid = pct_rgb(0.32)
    raw_shade = pct_rgb(0.16)

    # 色相偏移润色，保证暗部不发灰、高光不惨白
    skin_hi = lerp_rgb(raw_hi, adjust_hsv_rgb(raw_base, sat_mul=0.72, val_mul=1.18, hue_shift_deg=3), 0.35)
    skin_light = lerp_rgb(raw_light, adjust_hsv_rgb(raw_base, sat_mul=0.88, val_mul=1.08, hue_shift_deg=1.5), 0.30)
    skin_base = raw_base
    skin_warm = adjust_hsv_rgb(raw_base, sat_mul=1.08, val_mul=0.95, hue_shift_deg=-2.0)
    skin_mid = lerp_rgb(raw_mid, adjust_hsv_rgb(raw_base, sat_mul=1.12, val_mul=0.88, hue_shift_deg=-3.0), 0.40)
    skin_shade = lerp_rgb(raw_shade, adjust_hsv_rgb(raw_base, sat_mul=1.16, val_mul=0.77, hue_shift_deg=-4.5), 0.45)
    skin_deep = adjust_hsv_rgb(skin_shade, sat_mul=1.15, val_mul=0.80, hue_shift_deg=-3.0)

    # 2) 眉毛与瞳色采样
    brow_y = int(round(0.5 * (lm["brow_ly"] + lm["brow_ry"]) * H))
    brow_patch = face_arr[max(0, brow_y - 8) : min(H, brow_y + 8), int(W * 0.14) : int(W * 0.86)].reshape(-1, 3)
    brow_luma = brow_patch.mean(axis=1)
    brow_dark_px = brow_patch[brow_luma <= np.percentile(brow_luma, 16)]
    brow_dark = tuple(int(round(v)) for v in np.median(brow_dark_px, axis=0)) if len(brow_dark_px) else (58, 42, 32)
    # 防止过亮（如浅眉/逆光）导致看不清眉形
    if sum(brow_dark) / 3.0 > 110:
        brow_dark = adjust_hsv_rgb(brow_dark, sat_mul=1.1, val_mul=0.68)
    brow_mid = adjust_hsv_rgb(brow_dark, sat_mul=1.02, val_mul=1.32, hue_shift_deg=2.0)

    # 瞳色采样（在左右眼中心小窗口取最暗 25%）
    eye_samples = []
    for (ex, ey_p) in (lm["eye_l"], lm["eye_r"]):
        px, py = int(ex * W), int(ey_p * H)
        ep = face_arr[max(0, py - 8) : min(H, py + 8), max(0, px - 10) : min(W, px + 10)].reshape(-1, 3)
        if len(ep):
            el = ep.mean(axis=1)
            eye_samples.append(ep[el <= np.percentile(el, 22)])
    if eye_samples:
        e_all = np.vstack(eye_samples)
        iris_dark = tuple(int(round(v)) for v in np.median(e_all, axis=0))
        if sum(iris_dark) / 3.0 > 90:
            iris_dark = adjust_hsv_rgb(iris_dark, val_mul=0.58)
    else:
        iris_dark = (35, 28, 24)
    iris_mid = adjust_hsv_rgb(iris_dark, sat_mul=1.08, val_mul=1.55)

    # 3) 唇色与嘴缝采样
    my = int(lm["mouth_y"] * H)
    m_roi = face_arr[max(0, my - 6) : min(H, my + 12), int(W * 0.30) : int(W * 0.70)].reshape(-1, 3)
    if len(m_roi):
        m_luma = m_roi.mean(axis=1)
        m_line_px = m_roi[m_luma <= np.percentile(m_luma, 25)]
        mouth_line = tuple(int(round(v)) for v in np.median(m_line_px, axis=0))
        # 下唇略微偏暖粉，柔化融入肤色
        lip_px = m_roi[(m_luma >= np.percentile(m_luma, 45)) & (m_luma <= np.percentile(m_luma, 75))]
        lip_raw = tuple(int(round(v)) for v in np.median(lip_px, axis=0)) if len(lip_px) else lerp_rgb(mouth_line, skin_base, 0.5)
        lip_lower = lerp_rgb(lip_raw, adjust_hsv_rgb(skin_base, sat_mul=1.22, val_mul=0.95, hue_shift_deg=-10), 0.35)
    else:
        mouth_line = (156, 82, 64)
        lip_lower = (204, 145, 128)

    # 4) 发色与发型推测
    full_arr = np.asarray(full_img, dtype=np.uint8)
    FW, FH = full_img.size
    nx, ny, nw, nh = crop_box
    hair_style = "short_textured"
    hair_seed_rgb = adjust_hsv_rgb(brow_dark, val_mul=0.78)

    if framing != "closeup" and ny > 0.04:
        # 采样头顶上方区域发色（避开四角背景色）
        bg_corners = np.vstack([
            full_arr[: max(4, FH // 18), : max(4, FW // 18)].reshape(-1, 3),
            full_arr[: max(4, FH // 18), FW - max(4, FW // 18) :].reshape(-1, 3),
        ])
        bg_med = np.median(bg_corners, axis=0)

        hy0 = int(max(0, (ny - nh * 0.24) * FH))
        hy1 = int(min(FH, (ny + nh * 0.04) * FH))
        hx0 = int(max(0, (nx + nw * 0.24) * FW))
        hx1 = int(min(FW, (nx + nw * 0.76) * FW))
        if hy1 > hy0 + 4 and hx1 > hx0 + 4:
            h_block = full_arr[hy0:hy1, hx0:hx1]
            h_skin = compute_skin_mask(h_block)
            h_roi = h_block[~h_skin]
            if len(h_roi) > 25:
                dist_bg = np.linalg.norm(h_roi.astype(np.float32) - bg_med, axis=1)
                fg_hair = h_roi[dist_bg > 22]
                if len(fg_hair) > 20:
                    hl = fg_hair.mean(axis=1)
                    hair_seed_rgb = tuple(int(round(v)) for v in np.median(fg_hair[hl <= np.percentile(hl, 35)], axis=0))

        # 粗略检查双颊下方至肩部是否有大面积同发色像素 -> 推断长发/短发
        sy0 = int(min(FH - 4, (ny + nh * 0.75) * FH))
        sy1 = int(min(FH, (ny + nh * 1.30) * FH))
        sx_l0, sx_l1 = int(max(0, (nx - nw * 0.18) * FW)), int(min(FW, (nx + nw * 0.08) * FW))
        sx_r0, sx_r1 = int(max(0, (nx + nw * 0.92) * FW)), int(min(FW, (nx + nw * 1.18) * FW))
        side_patches = []
        if sy1 > sy0 + 4:
            if sx_l1 > sx_l0 + 2:
                side_patches.append(full_arr[sy0:sy1, sx_l0:sx_l1].reshape(-1, 3))
            if sx_r1 > sx_r0 + 2:
                side_patches.append(full_arr[sy0:sy1, sx_r0:sx_r1].reshape(-1, 3))
        if side_patches:
            sp = np.vstack(side_patches)
            match_hair = (np.linalg.norm(sp.astype(np.float32) - np.array(hair_seed_rgb), axis=1) < 42).mean()
            if match_hair > 0.38:
                hair_style = "long_straight"

    hair_deep = adjust_hsv_rgb(hair_seed_rgb, sat_mul=1.08, val_mul=0.62, hue_shift_deg=-2)
    hair_dark = hair_seed_rgb
    hair_mid = adjust_hsv_rgb(hair_seed_rgb, sat_mul=1.02, val_mul=1.22, hue_shift_deg=2)
    hair_hi = adjust_hsv_rgb(hair_seed_rgb, sat_mul=0.96, val_mul=1.42, hue_shift_deg=3)

    # 5) 服装主色检测（若照片包含上半身）
    outfit_detected = False
    outfit_primary = (41, 55, 77)    # 默认学院藏青
    outfit_accent = (122, 48, 52)    # 默认酒红点缀
    outfit_shirt = (236, 233, 226)
    pants_color = (51, 58, 71)
    outfit_style = "preppy" if glasses_info["style"] != "none" else "hoodie"

    if ny + nh < 0.84:
        cy0 = int(min(FH - 4, (ny + nh * 1.12) * FH))
        cy1 = int(min(FH, (ny + nh * 1.85) * FH))
        cx0 = int(max(0, (nx + nw * 0.05) * FW))
        cx1 = int(min(FW, (nx + nw * 0.95) * FW))
        if cy1 > cy0 + 8 and cx1 > cx0 + 8:
            c_roi = full_arr[cy0:cy1, cx0:cx1]
            c_skin = compute_skin_mask(c_roi)
            non_skin = c_roi[~c_skin]
            if len(non_skin) > 60:
                outfit_primary = tuple(int(round(v)) for v in np.median(non_skin, axis=0))
                # 自动生成协调的裤色与点缀色
                p_luma = sum(outfit_primary) / 3.0
                outfit_accent = adjust_hsv_rgb(outfit_primary, sat_mul=1.15, val_mul=0.72 if p_luma > 100 else 1.45, hue_shift_deg=18)
                pants_color = adjust_hsv_rgb(outfit_primary, sat_mul=0.65, val_mul=0.55 if p_luma > 95 else 0.88)
                outfit_style = "auto_match"
                outfit_detected = True

    # 鼻梁高光强度判断
    nose_strip = gray[int(H * (ey + 0.02)) : int(H * (ey + 0.24)), int(W * 0.42) : int(W * 0.56)]
    cheek_strip = gray[int(H * (ey + 0.08)) : int(H * (ey + 0.24)), int(W * 0.14) : int(W * 0.30)]
    nose_highlight = bool(nose_strip.size and cheek_strip.size and float(np.percentile(nose_strip, 85)) > float(np.median(cheek_strip)) + 14)

    # 上唇胡茬/阴影判断
    philtrum_roi = gray[int(max(0, (lm["mouth_y"] - 0.10) * H)) : int(max(1, (lm["mouth_y"] - 0.02) * H)), int(W * 0.30) : int(W * 0.70)]
    stubble = bool(philtrum_roi.size and float(np.percentile(philtrum_roi, 30)) < float(np.median(lumas)) - 18)

    return {
        "palette": {
            "skin_hi": rgb_to_hex(skin_hi),
            "skin_light": rgb_to_hex(skin_light),
            "skin_base": rgb_to_hex(skin_base),
            "skin_warm": rgb_to_hex(skin_warm),
            "skin_mid": rgb_to_hex(skin_mid),
            "skin_shade": rgb_to_hex(skin_shade),
            "skin_deep": rgb_to_hex(skin_deep),
            "brow_dark": rgb_to_hex(brow_dark),
            "brow_mid": rgb_to_hex(brow_mid),
            "hair_deep": rgb_to_hex(hair_deep),
            "hair_dark": rgb_to_hex(hair_dark),
            "hair_mid": rgb_to_hex(hair_mid),
            "hair_hi": rgb_to_hex(hair_hi),
            "iris_dark": rgb_to_hex(iris_dark),
            "iris_mid": rgb_to_hex(iris_mid),
            "mouth_line": rgb_to_hex(mouth_line),
            "lip_lower": rgb_to_hex(lip_lower),
            "glasses_frame": glasses_info["frame_color"],
            "outfit_primary": rgb_to_hex(outfit_primary),
            "outfit_accent": rgb_to_hex(outfit_accent),
            "outfit_shirt": rgb_to_hex(outfit_shirt),
            "pants_color": rgb_to_hex(pants_color),
            "shoe_color": "#241f1c",
        },
        "hair_style": hair_style,
        "outfit_style": outfit_style,
        "outfit_detected": outfit_detected,
        "nose_highlight": nose_highlight,
        "stubble": stubble,
    }


def analyze_portrait(img: Image.Image, manual_crop: Optional[List[float]] = None) -> Dict[str, Any]:
    """
    主入口：输入任意 PIL 图像 -> 输出完整结构化 SkinSpec + 视觉分析元信息。
    全程纯本地 NumPy / SciPy / OpenCV 运算，不调用任何外部 AI 接口。
    """
    img = ImageOps.exif_transpose(img).convert("RGB")
    W, H = img.size

    face_det = detect_face_region(img, manual_crop=manual_crop)
    nx, ny, nw, nh = face_det["crop_box"]
    px0, py0 = int(round(nx * W)), int(round(ny * H))
    px1, py1 = int(round((nx + nw) * W)), int(round((ny + nh) * H))
    px1 = max(px0 + 8, min(W, px1))
    py1 = max(py0 + 8, min(H, py1))

    face_crop = img.crop((px0, py0, px1, py1)).resize((256, 256), Image.Resampling.LANCZOS)
    face_arr = np.asarray(face_crop, dtype=np.uint8)

    lm = locate_facial_landmarks(face_arr)
    glasses = detect_glasses(face_arr, lm)
    pal_res = extract_palettes(img, face_arr, face_det["crop_box"], face_det["framing"], lm, glasses)

    brow_style = "asymmetric" if abs(lm["brow_tilt"]) >= 0.025 else "straight"

    skin_spec = {
        "resolution": "128",
        "face_mode": "crafted",
        "arm_model": "classic",
        "palette": pal_res["palette"],
        "face_features": {
            "expression": lm["expression"],
            "brow_style": brow_style,
            "brow_tilt": lm["brow_tilt"],
            "eye_style": "almond",
            "nose_highlight": pal_res["nose_highlight"],
            "stubble": pal_res["stubble"],
            "blush": False,
        },
        "hair": {
            "style": pal_res["hair_style"],
            "hat_volume": True,
        },
        "glasses": {
            "style": glasses["style"],
            "lens_tint": glasses["lens_tint"],
            "temple_arms": glasses["temple_arms"],
            "geo": glasses["geo"],
        },
        "outfit": {
            "style": pal_res["outfit_style"],
            "accessory": "none",
        },
        "overlays": {
            "enable_hat": True,
            "enable_body_layers": True,
        },
        "crop_box": face_det["crop_box"],
    }

    # 生成直观的中文诊断摘要
    framing_cn = {"closeup": "紧密人脸特写", "portrait": "半身人像", "fullbody": "远景/全身照"}.get(face_det["framing"], "人像")
    glasses_cn = {
        "none": "未检测到眼镜",
        "round_wire": "细金属圆框眼镜",
        "rect_wire": "细金属方框眼镜",
        "thick_black": "粗黑框眼镜",
        "sunglasses": "深色墨镜",
    }.get(glasses["style"], "眼镜")
    outfit_cn = "已自动采样照片上衣主色" if pal_res["outfit_detected"] else "未包含衣物，已自动匹配推荐穿搭"
    summary = f"识别为{framing_cn}（{face_det['method']}）· {glasses_cn}（置信度 {int(glasses['confidence'] * 100)}%）· {outfit_cn}"

    return {
        "skin_spec": skin_spec,
        "meta": {
            "image_size": [W, H],
            "framing": face_det["framing"],
            "detection_method": face_det["method"],
            "detection_confidence": face_det["confidence"],
            "landmarks": lm,
            "glasses_metrics": {
                "confidence": glasses["confidence"],
                "bridge_score": glasses["bridge_score"],
                "circle_score": glasses["circle_score"],
                "rect_score": glasses["rect_score"],
            },
            "opencv_enabled": HAS_CV2,
            "summary": summary,
        },
    }
