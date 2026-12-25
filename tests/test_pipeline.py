"""
MC Skin Forge 全链路自动化测试
覆盖：
1. 纯本地 CV 解析器（真实特写人像 + 合成半身无眼镜人像 + 合成墨镜人像）
2. 三分辨率皮肤渲染引擎（64×64 / 128×128 / 256×256 + 多种发型/眼镜/服饰/配饰）
3. UV 合规质检器（100% 实心基础层、0 杂色空白区）
4. FastAPI 接口端到端测试（/api/health, /api/default, /api/analyze, /api/render, /api/export_bundle）
"""

from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.analyzer import analyze_portrait
from backend.generator import generate_skin
from backend.validator import validate_skin


def make_synthetic_portrait(with_sunglasses: bool = False) -> Image.Image:
    """构造一张标准半身合成人像（蓝灰背景 + 深色头发 + 暖肤脸 + 红衣上半身）。"""
    im = Image.new("RGB", (320, 420), (210, 222, 236))
    d = ImageDraw.Draw(im)
    # 红色外套上半身
    d.rectangle([50, 255, 270, 420], fill=(165, 52, 58))
    # 脖子
    d.rectangle([135, 225, 185, 265], fill=(208, 165, 132))
    # 头发冠顶
    d.ellipse([86, 40, 234, 170], fill=(38, 28, 22))
    # 脸颊椭圆
    d.ellipse([96, 82, 224, 238], fill=(224, 182, 148))
    # 刘海
    d.chord([92, 48, 228, 130], start=180, end=360, fill=(38, 28, 22))
    # 眉毛
    d.rectangle([114, 128, 146, 134], fill=(48, 34, 26))
    d.rectangle([174, 128, 206, 134], fill=(48, 34, 26))
    # 眼睛
    d.ellipse([120, 146, 142, 158], fill=(242, 238, 234))
    d.ellipse([126, 147, 136, 157], fill=(28, 22, 18))
    d.ellipse([178, 146, 200, 158], fill=(242, 238, 234))
    d.ellipse([184, 147, 194, 157], fill=(28, 22, 18))
    if with_sunglasses:
        d.rectangle([110, 140, 152, 168], fill=(22, 24, 30))
        d.rectangle([168, 140, 210, 168], fill=(22, 24, 30))
        d.rectangle([152, 148, 168, 154], fill=(22, 24, 30))
    # 嘴巴
    d.line([142, 204, 178, 204], fill=(166, 82, 70), width=3)
    return im


def run_tests() -> None:
    print("=== 1. 测试合成半身人像（无眼镜 + 红衣采样） ===")
    syn = make_synthetic_portrait(with_sunglasses=False)
    r1 = analyze_portrait(syn)
    print("  摘要:", r1["meta"]["summary"])
    print("  裁剪框:", r1["skin_spec"]["crop_box"], "服装风格:", r1["skin_spec"]["outfit"]["style"], "主色:", r1["skin_spec"]["palette"]["outfit_primary"])
    assert r1["skin_spec"]["outfit"]["style"] == "auto_match", "半身照应自动采样服装主色"

    print("\n=== 2. 测试合成半身墨镜人像 ===")
    syn_sun = make_synthetic_portrait(with_sunglasses=True)
    r2 = analyze_portrait(syn_sun)
    print("  摘要:", r2["meta"]["summary"])
    print("  眼镜识别:", r2["skin_spec"]["glasses"]["style"], r2["meta"]["glasses_metrics"])

    env_photo = os.environ.get("MC_TEST_PHOTO", "").strip()
    real_path = Path(env_photo) if env_photo else None
    if real_path and real_path.exists():
        print("\n=== 3. 测试外部真实人像 ===")
        real_img = Image.open(real_path)
        r3 = analyze_portrait(real_img)
        print("  摘要:", r3["meta"]["summary"])
        print("  眼镜指标:", json.dumps(r3["meta"]["glasses_metrics"], ensure_ascii=False))
        for res, fm in (("64", "crafted"), ("128", "crafted"), ("256", "photo")):
            sp = json.loads(json.dumps(r3["skin_spec"]))
            sp["resolution"] = res
            sp["face_mode"] = fm
            sk = generate_skin(sp, real_img)
            val = validate_skin(sk)
            print(f"  渲染 {res}x{res} ({fm}): valid={val['valid']}, score={val['score']}/100")
            assert val["valid"], f"UV 质检未通过: {val['issues']}"

    print("\n=== 4. 测试 9 套穿搭 × 5 种 3D 配饰全组合合规性 ===")
    for outfit in ("auto_match", "preppy", "hoodie", "suit", "jacket", "armor", "hanfu", "cyber", "steve"):
        for acc in ("none", "headphones", "scarf", "cap", "crown"):
            sp = json.loads(json.dumps(r1["skin_spec"]))
            sp["outfit"]["style"] = outfit
            sp["outfit"]["accessory"] = acc
            sk = generate_skin(sp, syn)
            val = validate_skin(sk)
            assert val["valid"], f"{outfit}/{acc} 质检失败: {val['issues']}"
    print("  45 种穿搭与外层配饰组合 100% 通过 UV 质检")

    print("\n=== 5. 测试 FastAPI 端到端接口（直调路由函数） ===")
    import asyncio
    from fastapi import UploadFile
    from backend.server import RenderRequest, api_analyze, api_default, api_export_bundle, api_health, api_render

    assert api_health()["status"] == "ok"
    d_data = api_default()
    assert d_data["validation"]["valid"]

    buf = io.BytesIO()
    (Image.open(real_path) if (real_path and real_path.exists()) else syn).save(buf, format="PNG")
    buf.seek(0)
    up = UploadFile(filename="face.png", file=buf)
    a_resp = asyncio.run(api_analyze(file=up))
    adata = json.loads(a_resp.body.decode("utf-8"))
    sid = adata["session_id"]
    spec = adata["skin_spec"]
    print(f"  /api/analyze 成功: session={sid}, elapsed={adata['meta']['elapsed_ms']}ms, score={adata['validation']['score']}")

    spec["outfit"]["style"] = "hoodie"
    spec["outfit"]["accessory"] = "headphones"
    ren_resp = asyncio.run(api_render(RenderRequest(session_id=sid, skin_spec=spec)))
    rdata = json.loads(ren_resp.body.decode("utf-8"))
    assert rdata["validation"]["valid"]
    print(f"  /api/render 成功: elapsed={rdata['elapsed_ms']}ms")

    z_resp = asyncio.run(api_export_bundle(RenderRequest(session_id=sid, skin_spec=spec)))
    with zipfile.ZipFile(io.BytesIO(z_resp.body)) as zf:
        names = zf.namelist()
        print("  /api/export_bundle 包含文件:", names)
        assert "skin_classic_64x64.png" in names and "skin_crafted_128x128.png" in names

    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
