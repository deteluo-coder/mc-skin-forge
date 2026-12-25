"""
MC Skin Forge 本地 FastAPI 后端服务

特性：
- 零外部 AI API、纯本地离线秒级响应；
- 内存 LRU 会话缓存上传原图，修改任何参数/分辨率/服装均无需重复上传，毫秒级重绘；
- 支持一键打包导出 64×64 + 128×128 + 256×256 三分辨率 ZIP 合集。
"""

from __future__ import annotations

import base64
import io
import json
import socket
import time
import uuid
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from .analyzer import HAS_CV2, analyze_portrait
from .generator import default_skin_spec, generate_skin, merge_spec
from .validator import validate_skin

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(title="MC Skin Forge", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 轻量内存 LRU 原图缓存（最多保留 24 张会话原图）
MAX_SESSIONS = 24
SESSION_IMAGES: "OrderedDict[str, Image.Image]" = OrderedDict()


def _put_session_image(img: Image.Image) -> str:
    sid = uuid.uuid4().hex[:12]
    SESSION_IMAGES[sid] = img
    SESSION_IMAGES.move_to_end(sid)
    while len(SESSION_IMAGES) > MAX_SESSIONS:
        SESSION_IMAGES.popitem(last=False)
    return sid


def _get_session_image(sid: Optional[str]) -> Optional[Image.Image]:
    if not sid or sid not in SESSION_IMAGES:
        return None
    SESSION_IMAGES.move_to_end(sid)
    return SESSION_IMAGES[sid]


def _img_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=86)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class RenderRequest(BaseModel):
    session_id: Optional[str] = None
    skin_spec: Dict[str, Any]


def _detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "engine": "MC Skin Forge Pure Local CV",
        "ai_api_required": False,
        "opencv_enabled": HAS_CV2,
        "sessions_cached": len(SESSION_IMAGES),
        "lan_url": f"http://{_detect_lan_ip()}:8765",
    }


@app.get("/api/default")
def api_default() -> Dict[str, Any]:
    """返回初始默认皮肤与规格，确保打开工作台即可交互预览 3D 模型。"""
    spec = default_skin_spec()
    skin = generate_skin(spec, source_image=None)
    return {
        "skin_spec": spec,
        "skin_data_url": _img_to_data_url(skin, "PNG"),
        "validation": validate_skin(skin),
        "meta": {
            "summary": "当前为默认工坊示例模型 · 上传任意自拍或人像照即可纯本地自动建模",
            "opencv_enabled": HAS_CV2,
        },
    }


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    manual_crop: Optional[str] = Form(default=None),
    resolution: str = Form(default="128"),
    face_mode: str = Form(default="crafted"),
) -> JSONResponse:
    """上传人像照片 -> 本地视觉解析特征 -> 自动生成皮肤 PNG 与质检报告。"""
    t0 = time.perf_counter()
    raw = await file.read()
    if not raw or len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="请上传 20MB 以内的有效图片文件")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"图片解析失败：{exc}") from exc

    # 限制超大原图最大边 1600px 以兼顾精度与内存
    if max(img.size) > 1600:
        img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)

    crop_parsed: Optional[List[float]] = None
    if manual_crop:
        try:
            vals = json.loads(manual_crop)
            if isinstance(vals, list) and len(vals) == 4:
                crop_parsed = [float(v) for v in vals]
        except Exception:
            crop_parsed = None

    sid = _put_session_image(img)
    analysis = analyze_portrait(img, manual_crop=crop_parsed)
    spec = analysis["skin_spec"]
    if resolution in ("64", "128", "256"):
        spec["resolution"] = resolution
    if face_mode in ("crafted", "photo"):
        spec["face_mode"] = face_mode

    skin = generate_skin(spec, source_image=img)
    val = validate_skin(skin)

    preview = img.copy()
    preview.thumbnail((360, 360), Image.Resampling.LANCZOS)

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    analysis["meta"]["elapsed_ms"] = elapsed_ms

    return JSONResponse(
        {
            "session_id": sid,
            "skin_spec": spec,
            "meta": analysis["meta"],
            "skin_data_url": _img_to_data_url(skin, "PNG"),
            "photo_preview_url": _img_to_data_url(preview, "JPEG"),
            "validation": val,
        }
    )


@app.post("/api/reanalyze_crop")
async def api_reanalyze_crop(req: RenderRequest) -> JSONResponse:
    """用户手动调整人脸框后，直接复用缓存原图重新解析五官/眼镜/肤色，无需重传图片。"""
    img = _get_session_image(req.session_id)
    if img is None:
        raise HTTPException(status_code=404, detail="原图会话已过期，请重新上传照片")
    t0 = time.perf_counter()
    manual_crop = req.skin_spec.get("crop_box")
    analysis = analyze_portrait(img, manual_crop=manual_crop)
    spec = analysis["skin_spec"]
    # 保留用户当前所选分辨率和贴图模式
    spec["resolution"] = req.skin_spec.get("resolution", spec["resolution"])
    spec["face_mode"] = req.skin_spec.get("face_mode", spec["face_mode"])
    spec["arm_model"] = req.skin_spec.get("arm_model", spec["arm_model"])
    skin = generate_skin(spec, source_image=img)
    analysis["meta"]["elapsed_ms"] = int(round((time.perf_counter() - t0) * 1000))
    return JSONResponse(
        {
            "session_id": req.session_id,
            "skin_spec": spec,
            "meta": analysis["meta"],
            "skin_data_url": _img_to_data_url(skin, "PNG"),
            "validation": validate_skin(skin),
        }
    )


@app.post("/api/render")
async def api_render(req: RenderRequest) -> JSONResponse:
    """根据用户微调后的 SkinSpec 实时重绘皮肤（毫秒级）。"""
    t0 = time.perf_counter()
    img = _get_session_image(req.session_id)
    spec = merge_spec(req.skin_spec)
    skin = generate_skin(spec, source_image=img)
    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return JSONResponse(
        {
            "skin_spec": spec,
            "skin_data_url": _img_to_data_url(skin, "PNG"),
            "validation": validate_skin(skin),
            "elapsed_ms": elapsed_ms,
        }
    )


@app.post("/api/export_bundle")
async def api_export_bundle(req: RenderRequest) -> Response:
    """一键打包导出 64×64 原版 + 128×128 精绘 + 256×256 原图贴脸三件套 ZIP。"""
    img = _get_session_image(req.session_id)
    base_spec = merge_spec(req.skin_spec)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        variants = [
            ("skin_classic_64x64.png", "64", "crafted"),
            ("skin_crafted_128x128.png", "128", "crafted"),
        ]
        if img is not None:
            variants.append(("skin_photo_256x256.png", "256", "photo"))
        else:
            variants.append(("skin_crafted_256x256.png", "256", "crafted"))

        for fname, res, fmode in variants:
            sp = json.loads(json.dumps(base_spec))
            sp["resolution"] = res
            sp["face_mode"] = fmode
            im = generate_skin(sp, source_image=img)
            ibuf = io.BytesIO()
            im.save(ibuf, format="PNG", optimize=True)
            zf.writestr(fname, ibuf.getvalue())

        zf.writestr("skin_spec.json", json.dumps(base_spec, ensure_ascii=False, indent=2).encode("utf-8"))
        readme = (
            "MC Skin Forge 导出皮肤包\n"
            "========================\n"
            "1. skin_classic_64x64.png  : 官方原版标准（Minecraft Java 官网 / 基岩版 / 网易版 直接上传）\n"
            "2. skin_crafted_128x128.png: 128×128 精绘高清版（基岩版原生高清 / Java 高清皮肤模组）\n"
            "3. skin_photo_256x256.png  : 256×256 超清原图贴脸版 + 3D 立体眼镜外层\n"
            "4. skin_spec.json          : 完整可复现参数配置（可在工坊重新导入/微调）\n"
        )
        zf.writestr("使用说明.txt", readme.encode("utf-8"))

    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="mc_skin_forge_bundle.zip"'},
    )


# 挂载静态前端资源
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


def main() -> None:
    import uvicorn

    uvicorn.run("backend.server:app", host="127.0.0.1", port=8765, reload=False)


if __name__ == "__main__":
    main()
