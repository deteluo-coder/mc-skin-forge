"""
MC Skin Forge · 抖音 9:16 (1080×1920 30fps) 全自动配音讲解视频生成脚本

生成管线（纯本地 + Edge Neural TTS + FFmpeg）：
1. 使用 edge-tts（zh-CN-YunxiNeural）按 5 幕分镜生成清晰自然中文配音，并精确测量每幕时长；
2. 用 NumPy/SciPy 合成无版权风险的 118 BPM 像素科技节拍 BGM + 转场重低音 Drop/Whoosh 音效，自动压低混音；
3. 使用真实的 backend.analyzer + backend.generator + scripts.mc_renderer_3d 生成 30fps 流畅 3D 旋转/行走/招手角色帧；
4. 严格遵循抖音竖屏安全边距（顶部避让 14%、底部避让 20%、右侧留白），带动态弹性字幕与高清 UI 演示；
5. 直接管道流送入 ffmpeg 编码 H.264 + AAC 48kHz 标准 MP4（兼容抖音/剪映/微信视频号直发）。

用法：
  python scripts/build_douyin_video.py --photo path/to/face.jpg --out video_output/mc_skin_forge_douyin_9x16.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.analyzer import analyze_portrait
from backend.generator import default_skin_spec, generate_skin
from scripts.mc_renderer_3d import render_minecraft_3d

W, H = 1080, 1920
FPS = 30
SR = 48000

SCENES = [
    {
        "id": "hook",
        "voice": "想把自己的脸做成我的世界皮肤？别再花钱买会员，也别让AI画成一坨糊马赛克了！",
        "subtitles": [
            (0.00, 0.42, "想把自己的脸", "做成《我的世界》皮肤？"),
            (0.42, 0.72, "别再花钱买会员", "也别让 AI 抽卡画糊了！"),
            (0.72, 1.00, "发糊 · 错位 · 收费", "这些痛点今天彻底解决"),
        ],
        "pad_after": 0.30,  # 含 0.3s Silence Drop 蓄力
    },
    {
        "id": "reveal",
        "voice": "我做了一款完全免费、开源，甚至不需要接任何AI接口的纯本地皮肤工坊，MC Skin Forge！",
        "subtitles": [
            (0.00, 0.45, "完全免费 · 开源", "无需任何 AI 接口！"),
            (0.45, 1.00, "纯本地皮肤工坊", "MC Skin Forge 正式亮相"),
        ],
        "pad_after": 0.25,
    },
    {
        "id": "tech",
        "voice": "拖入一张照片，几十毫秒纯本地自动定位人脸、识别眼镜框型和真实肤色！同步生成原版六十四、高清精绘和原图贴脸三个版本！",
        "subtitles": [
            (0.00, 0.36, "拖入照片 毫秒级本地直出", "自动定位人脸 · 识别眼镜与肤色"),
            (0.36, 0.68, "一图同步生成三版本", "64× 原版 · 128× 精绘"),
            (0.68, 1.00, "更有 256× 原图贴脸版", "3D 立体眼镜悬浮在脸上！"),
        ],
        "pad_after": 0.25,
    },
    {
        "id": "douyin",
        "voice": "内置钻石战甲、国潮新中式、赛博风衣等九套热门穿搭，还能戴王冠和3D耳机！不满意直接用3D画笔涂像素，点一下就能录好抖音九比十六展示视频！",
        "subtitles": [
            (0.00, 0.36, "九套热门穿搭一键切换", "钻石战甲 · 国潮 · 赛博风衣"),
            (0.36, 0.68, "黄金王冠 & 3D 耳机外层", "还能在 3D 表面直接画笔精修"),
            (0.68, 1.00, "内置抖音 9:16 一键出片", "6 秒自动录制 360° 炫酷视频"),
        ],
        "pad_after": 0.25,
    },
    {
        "id": "cta",
        "voice": "代码已全部开源上传 GitHub，下载解压双击一键启动脚本，浏览器拖图一秒出皮肤！Java版、手机基岩版和网易版全支持，点赞收藏赶紧去试试吧！",
        "subtitles": [
            (0.00, 0.38, "代码已全部开源 GitHub", "下载解压 · 双击脚本秒启"),
            (0.38, 0.72, "Java / 基岩 / 网易版全支持", "一键打包三分辨率 ZIP"),
            (0.72, 1.00, "点赞收藏防走丢", "主页 / 评论区看开源地址！"),
        ],
        "pad_after": 0.90,
    },
]


def load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    paths = (
        [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\Dengb.ttf", r"C:\Windows\Fonts\simhei.ttf"]
        if bold
        else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\Deng.ttf"]
    )
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_XL = load_font(68, True)
F_LG = load_font(52, True)
F_MD = load_font(38, True)
F_SM = load_font(28, True)
F_XS = load_font(24, False)
F_MONO = load_font(34, True)


def ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    c1, c3 = 1.70158, 2.70158
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def find_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    winget = Path.home() / r"AppData\Local\Microsoft\WinGet\Packages"
    for p in winget.rglob("ffmpeg.exe"):
        return str(p)
    raise RuntimeError("未找到 ffmpeg.exe，请确认已安装 FFmpeg")


async def synth_voices(tmp_dir: Path) -> List[Tuple[Path, float]]:
    """逐幕调用 edge-tts 生成清晰中文男声配音（带断点缓存与自动重试），并测量精确时长。"""
    ff = find_ffmpeg()
    results = []
    for sc in SCENES:
        mp3 = tmp_dir / f"vo_{sc['id']}.mp3"
        wav = tmp_dir / f"vo_{sc['id']}.wav"
        if not (wav.exists() and wav.stat().st_size > 8000):
            last_err = None
            voices = ("zh-CN-YunxiNeural", "zh-CN-YunxiNeural", "zh-CN-YunyangNeural", "zh-CN-XiaoxiaoNeural")
            for attempt, voice in enumerate(voices, 1):
                try:
                    comm = edge_tts.Communicate(sc["voice"], voice=voice, rate="+10%", pitch="+2Hz")
                    await comm.save(str(mp3))
                    subprocess.run(
                        [ff, "-y", "-i", str(mp3), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"  [配音重试 {attempt}/{len(voices)}] {sc['id']}: {exc}")
                    await asyncio.sleep(1.5 * attempt)
            if last_err is not None:
                raise last_err
        with wave.open(str(wav), "rb") as wf:
            dur = wf.getnframes() / float(wf.getframerate())
        results.append((wav, dur))
        print(f"  [配音完成] {sc['id']:8s}: {dur:.2f}s")
    return results


def build_audio_track(vo_list: List[Tuple[Path, float]], out_wav: Path) -> List[Dict]:
    """拼接配音轨 + 合成无版权像素电子节拍 BGM + 重低音 Drop/Whoosh 转场音效，输出立体声 48kHz WAV。"""
    timeline = []
    cur = 0.0
    for sc, (wav_p, dur) in zip(SCENES, vo_list):
        total = dur + sc["pad_after"]
        timeline.append({"id": sc["id"], "start": cur, "vo_dur": dur, "dur": total, "wav": wav_p, "subtitles": sc["subtitles"]})
        cur += total

    total_dur = cur
    N = int(math.ceil(total_dur * SR))
    vo_buf = np.zeros(N, dtype=np.float32)

    for seg in timeline:
        with wave.open(str(seg["wav"]), "rb") as wf:
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        s0 = int(round(seg["start"] * SR))
        s1 = min(N, s0 + len(raw))
        vo_buf[s0:s1] += raw[: s1 - s0]

    # 合成干净轻快 118 BPM 像素风科技电子 BGM（Drop 从 Scene 2 开始爆发！）
    t = np.arange(N, dtype=np.float32) / SR
    bgm = np.zeros(N, dtype=np.float32)
    drop_t = timeline[1]["start"]
    beat_sec = 60.0 / 118.0

    # Scene 1 低沉悬念心跳低频脉冲
    s1_mask = t < (drop_t - 0.28)
    hb_phase = (t[s1_mask] % 0.72)
    hb = np.exp(-hb_phase * 14.0) * np.sin(2 * np.pi * 62.0 * hb_phase) * 0.24
    bgm[s1_mask] += hb

    # Scene 2 起点重低音 Bass Drop 撞击 + 轻柔电子扫频
    drop_i = int(round(drop_t * SR))
    drop_len = min(N - drop_i, int(0.85 * SR))
    if drop_len > 0:
        dt = np.arange(drop_len, dtype=np.float32) / SR
        freq = 120.0 * np.exp(-dt * 5.2) + 36.0
        phase = 2 * np.pi * np.cumsum(freq) / SR
        bgm[drop_i : drop_i + drop_len] += np.sin(phase) * np.exp(-dt * 3.8) * 0.45

    # Scene 2~5 轻快像素风和弦分解与干净鼓点（Cmaj7 -> Am7 -> Fmaj7 -> G6）
    chords = [
        [261.63, 329.63, 392.00, 493.88],  # Cmaj7
        [220.00, 261.63, 329.63, 392.00],  # Am7
        [174.61, 220.00, 261.63, 329.63],  # Fmaj7
        [196.00, 246.94, 293.66, 329.63],  # G6
    ]
    b_start = drop_t
    step = 0
    while b_start < total_dur - 0.15:
        i0 = int(round(b_start * SR))
        # Kick 每拍 0, 2
        if step % 2 == 0:
            klen = min(N - i0, int(0.16 * SR))
            kt = np.arange(klen, dtype=np.float32) / SR
            kf = 110.0 * np.exp(-kt * 28.0) + 46.0
            bgm[i0 : i0 + klen] += np.sin(2 * np.pi * np.cumsum(kf) / SR) * np.exp(-kt * 16.0) * 0.22
        # 像素感清脆八分音符琶音（柔和三角/正弦混合，不刺耳）
        chord = chords[(step // 4) % len(chords)]
        for sub in (0, 1):
            ni = i0 + int(round(sub * beat_sec * 0.5 * SR))
            nlen = min(N - ni, int(beat_sec * 0.45 * SR))
            if nlen <= 0:
                continue
            nt = np.arange(nlen, dtype=np.float32) / SR
            f0 = chord[(step * 2 + sub) % len(chord)]
            tone = (0.75 * np.sin(2 * np.pi * f0 * nt) + 0.25 * np.sin(2 * np.pi * f0 * 2.0 * nt))
            env = np.minimum(1.0, nt / 0.008) * np.exp(-nt * 7.5)
            bgm[ni : ni + nlen] += tone * env * 0.095
        b_start += beat_sec
        step += 1

    # 转场轻柔提示音（Scene 3, 4, 5）
    for seg in timeline[2:]:
        wi = int(round(seg["start"] * SR))
        wlen = min(N - wi, int(0.24 * SR))
        if wlen > 0:
            wt = np.arange(wlen, dtype=np.float32) / SR
            wf = 380.0 + 460.0 * (wt / 0.24)
            bgm[wi : wi + wlen] += np.sin(2 * np.pi * np.cumsum(wf) / SR) * np.sin(np.pi * wt / 0.24) * 0.14

    # 尾声柔和淡出
    fade_n = int(min(N, 1.0 * SR))
    bgm[N - fade_n :] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    # 清晰人声主导 + BGM 压低避让（人声绝对清晰！）
    mix_l = np.clip(vo_buf * 0.92 + bgm * 0.34, -0.96, 0.96)
    mix_r = np.clip(vo_buf * 0.92 + bgm * 0.34, -0.96, 0.96)
    stereo = np.stack([mix_l, mix_r], axis=1)
    pcm = (stereo * 32767.0).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    return timeline


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font: ImageFont.FreeTypeFont, fill, stroke_w: int = 0, stroke_fill=(8, 12, 20, 255)) -> None:
    bb = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    tw = bb[2] - bb[0]
    draw.text((cx - tw // 2, y), text, font=font, fill=fill, stroke_width=stroke_w, stroke_fill=stroke_fill)


def draw_subtitle_bar(canvas: Image.Image, seg_local_t: float, seg_dur: float, subtitles: List[Tuple[float, float, str, str]]) -> None:
    """绘制抖音高识别度双行弹性大字字幕（严格位于底部 20% 遮挡区之上，y ≈ 1340~1485）。"""
    frac = seg_local_t / max(0.01, seg_dur)
    active = None
    for s0, s1, l1, l2 in subtitles:
        if s0 <= frac <= s1 + 0.02:
            active = (s0, s1, l1, l2)
            break
    if not active:
        return
    s0, _, l1, l2 = active
    local_in = max(0.0, (frac - s0) * seg_dur)
    pop = ease_out_back(min(1.0, local_in / 0.18))
    y_off = int((1.0 - pop) * 24)

    draw = ImageDraw.Draw(canvas)
    box_y0, box_y1 = 1355 + y_off, 1495 + y_off
    draw.rounded_rectangle([72, box_y0, W - 110, box_y1], radius=22, fill=(10, 14, 24, 215), outline=(59, 130, 246, 170), width=3)
    cx = (72 + W - 110) // 2
    draw_centered_text(draw, cx, box_y0 + 18, l1, F_MD, fill=(250, 204, 21, 255), stroke_w=3)
    draw_centered_text(draw, cx, box_y0 + 74, l2, F_MD, fill=(248, 250, 252, 255), stroke_w=3)


def make_base_backdrop(accent_rgb: Tuple[int, int, int] = (59, 130, 246)) -> Image.Image:
    """预渲染 1080×1920 高级暗色工坊背景（带柔和顶部光晕与细微像素网格）。"""
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, W, dtype=np.float32)[None, :]
    r = 11 + 10 * (1 - yy)
    g = 15 + 14 * (1 - yy)
    b = 24 + 22 * (1 - yy)
    glow = np.exp(-((xx - 0.5) ** 2 / 0.22 + (yy - 0.36) ** 2 / 0.14))
    r = np.clip(r + glow * accent_rgb[0] * 0.20, 0, 255)
    g = np.clip(g + glow * accent_rgb[1] * 0.20, 0, 255)
    b = np.clip(b + glow * accent_rgb[2] * 0.20, 0, 255)
    arr = np.stack([r, g, b], axis=2).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB").convert("RGBA")
    d = ImageDraw.Draw(im)
    for x in range(0, W, 60):
        d.line([(x, 0), (x, H)], fill=(25, 34, 52, 255), width=1)
    for y in range(0, H, 60):
        d.line([(0, y), (W, y)], fill=(25, 34, 52, 255), width=1)
    return im


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 MC Skin Forge 9:16 抖音高清配音讲解视频")
    parser.add_argument("--photo", required=True, help="演示用人像照片路径")
    parser.add_argument("--ui-shot", default=None, help="可选：真实 Web 工作室界面截图路径")
    parser.add_argument("--out", default=str(ROOT / "video_output" / "mc_skin_forge_douyin_9x16.mp4"), help="输出 MP4 路径")
    args = parser.parse_args()

    out_mp4 = Path(args.out)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_mp4.parent / "_tmp_build"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 正在使用 Edge Neural TTS 生成抖音解说配音...")
    vo_list = asyncio.run(synth_voices(tmp_dir))
    mixed_wav = tmp_dir / "master_audio.wav"
    timeline = build_audio_track(vo_list, mixed_wav)
    total_dur = timeline[-1]["start"] + timeline[-1]["dur"]
    total_frames = int(math.ceil(total_dur * FPS))
    print(f"    总时长: {total_dur:.2f}s ({total_frames} 帧 @ {FPS}fps)")

    print("2/4 正在调用真实本地引擎生成皮肤素材...")
    src_photo = Image.open(args.photo).convert("RGB")
    analysis = analyze_portrait(src_photo)
    spec_base = analysis["skin_spec"]
    meta_info = analysis["meta"]
    crop_box = spec_base.get("crop_box", [0.0, 0.0, 1.0, 1.0])
    g_cn = {
        "none": "无眼镜（清爽裸眼）",
        "round_wire": "细金属圆框眼镜",
        "rect_wire": "细金属方框眼镜",
        "thick_black": "复古黑框眼镜",
        "sunglasses": "深色墨镜",
    }.get(spec_base["glasses"]["style"], "立体眼镜")
    g_conf = int(round(meta_info["glasses_metrics"]["confidence"] * 100))
    f_cn = {"closeup": "紧密正面特写", "portrait": "半身人像", "fullbody": "全身人像"}.get(meta_info["framing"], "人像")

    def make_variant(res: str, fmode: str, outfit: str, acc: str = "none"):
        sp = json.loads(json.dumps(spec_base))
        sp["resolution"] = res
        sp["face_mode"] = fmode
        sp["outfit"]["style"] = outfit
        sp["outfit"]["accessory"] = acc
        return generate_skin(sp, src_photo)

    skin_64 = make_variant("64", "crafted", spec_base["outfit"]["style"])
    skin_128 = make_variant("128", "crafted", spec_base["outfit"]["style"])
    skin_256 = make_variant("256", "photo", "hoodie")
    skin_armor = make_variant("128", "crafted", "armor", "crown")
    skin_hanfu = make_variant("128", "crafted", "hanfu", "none")
    skin_cyber = make_variant("128", "crafted", "cyber", "headphones")

    # 准备照片素材与模拟“AI发糊失败品”对照图（按人脸裁切框取方图，防止半身照对比失焦）
    sw_p, sh_p = src_photo.size
    side_p = min(sw_p, sh_p)
    photo_sq = src_photo.crop(((sw_p - side_p) // 2, (sh_p - side_p) // 2, (sw_p + side_p) // 2, (sh_p + side_p) // 2)).resize((400, 400), Image.Resampling.LANCZOS)
    bad_ai = photo_sq.resize((9, 9), Image.Resampling.BILINEAR).resize((400, 400), Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(2.2))
    # 故意叠一点紫底伪影模拟普通 AI 扩散失败
    bad_draw = ImageDraw.Draw(bad_ai)
    bad_draw.rectangle([0, 0, 400, 56], fill=(168, 56, 198))
    bad_draw.rectangle([0, 344, 400, 400], fill=(168, 56, 198))

    ui_shot_img = None
    if args.ui_shot and Path(args.ui_shot).exists():
        ui_shot_img = Image.open(args.ui_shot).convert("RGBA")

    bg_dark = make_base_backdrop((50, 70, 110))
    bg_hero = make_base_backdrop((59, 130, 246))
    bg_gold = make_base_backdrop((235, 165, 50))
    bg_cyan = make_base_backdrop((34, 211, 238))

    print("3/4 正在实时渲染 1080×1920 30fps 视频帧并编码 MP4...", flush=True)
    ff = find_ffmpeg()
    ff_log = open(tmp_dir / "ffmpeg.log", "wb")
    cmd = [
        ff, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(mixed_wav),
        "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
        "-movflags", "+faststart", "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log)

    # 关键帧抽检导出，方便后续视觉自检
    sample_frames = {int(seg["start"] * FPS + seg["dur"] * FPS * 0.52): seg["id"] for seg in timeline}

    for fi in range(total_frames):
        gt = fi / float(FPS)
        # 定位当前幕
        seg = timeline[-1]
        for s in timeline:
            if s["start"] <= gt < s["start"] + s["dur"]:
                seg = s
                break
        lt = gt - seg["start"]
        frac = lt / max(0.01, seg["dur"])
        sid = seg["id"]

        # Scene 1 结尾 0.26s Silence Drop 黑屏转场张力
        if sid == "hook" and lt > seg["dur"] - 0.26:
            frame = Image.new("RGBA", (W, H), (6, 8, 12, 255))
            d = ImageDraw.Draw(frame)
            draw_centered_text(d, W // 2, H // 2 - 40, "直到我做出了它", F_LG, fill=(250, 204, 21, 255))
        elif sid == "hook":
            frame = bg_dark.copy()
            d = ImageDraw.Draw(frame)
            pop = ease_out_back(min(1.0, lt / 0.35))
            draw_centered_text(d, W // 2, 285, "照片变 MC 皮肤", F_XL, fill=(248, 250, 252, 255), stroke_w=4)
            draw_centered_text(d, W // 2, 372, "别再花冤枉钱 & 踩坑 AI 糊图", F_SM, fill=(248, 113, 113, 255))

            # 左边原图卡片，右边失败AI马赛克对比
            card_y = 480 + int((1 - pop) * 40)
            # 左卡片：原图
            d.rounded_rectangle([68, card_y, 508, card_y + 520], radius=22, fill=(22, 28, 40, 255), outline=(59, 130, 246, 255), width=3)
            frame.paste(photo_sq, (88, card_y + 20))
            draw_centered_text(d, 288, card_y + 444, "你的自拍原图", F_SM, fill=(226, 232, 240, 255))

            # 右卡片：常见AI翻车效果
            d.rounded_rectangle([544, card_y, 984, card_y + 520], radius=22, fill=(36, 18, 24, 255), outline=(239, 68, 68, 255), width=3)
            frame.paste(bad_ai, (564, card_y + 20))
            # 红色斜叉
            d.line([(595, card_y + 55), (930, card_y + 390)], fill=(239, 68, 68, 230), width=12)
            d.line([(930, card_y + 55), (595, card_y + 390)], fill=(239, 68, 68, 230), width=12)
            draw_centered_text(d, 764, card_y + 444, "普通 AI：糊/紫底/收费", F_SM, fill=(252, 165, 165, 255))

            # 中部标签胶囊
            d.rounded_rectangle([140, 1065, 910, 1165], radius=18, fill=(26, 32, 46, 235), outline=(71, 85, 105, 255), width=2)
            draw_centered_text(d, 525, 1094, "有没有 免费 · 本地 · 清晰 的终极解法？", F_SM, fill=(250, 204, 21, 255))

        elif sid == "reveal":
            frame = bg_hero.copy()
            d = ImageDraw.Draw(frame)
            pop = ease_out_back(min(1.0, lt / 0.32))
            # 顶部大字爆发亮相
            draw_centered_text(d, W // 2, 270, "MC SKIN FORGE", F_XL, fill=(250, 204, 21, 255), stroke_w=5)
            draw_centered_text(d, W // 2, 355, "纯本地 · 零 AI 接口 · 免费开源", F_MD, fill=(241, 245, 249, 255), stroke_w=3)

            # 3D 旋转主角色大舞台
            d.ellipse([260, 1065, 790, 1155], fill=(8, 12, 20, 180))
            yaw = -25.0 + ease_out_cubic(frac) * 390.0
            im3d = render_minecraft_3d(skin_128, width=330, height=380, yaw_deg=yaw, pitch_deg=10, dist=52, target_y=16.5, pose="idle", t_sec=lt, supersample=1).resize((660, 760), Image.Resampling.NEAREST)
            frame.alpha_composite(im3d, (195, 415 + int((1 - pop) * 45)))

            # 三个硬核卖点胶囊
            pills = [("零费用", (34, 197, 94)), ("无需显卡", (59, 130, 246)), ("隐私不出电脑", (245, 158, 11))]
            for idx, (txt, col) in enumerate(pills):
                px0 = 86 + idx * 305
                d.rounded_rectangle([px0, 1210, px0 + 280, 1284], radius=16, fill=(20, 27, 42, 240), outline=(*col, 255), width=3)
                draw_centered_text(d, px0 + 140, 1228, txt, F_SM, fill=(248, 250, 252, 255))

        elif sid == "tech":
            frame = bg_hero.copy()
            d = ImageDraw.Draw(frame)
            if frac < 0.36:
                # 阶段 A：照片 CV 绿框扫描 + 45ms 数据翻滚
                sub_k = frac / 0.36
                draw_centered_text(d, W // 2, 275, "纯本地视觉解析", F_LG, fill=(248, 250, 252, 255), stroke_w=4)
                ms_val = int(round(45 * ease_out_cubic(min(1.0, sub_k * 1.4))))
                draw_centered_text(d, W // 2, 345, f"单张耗时仅 {ms_val} ms · 零外部 API", F_MD, fill=(74, 222, 128, 255))

                # 中央扫描照片框 + 实时绘制算法定位到的绿色人脸框
                bx, by, bs = 240, 450, 560
                d.rounded_rectangle([bx - 14, by - 14, bx + bs + 14, by + bs + 14], radius=24, fill=(18, 24, 36, 255), outline=(34, 197, 94, 255), width=4)
                frame.paste(src_photo.resize((bs, bs), Image.Resampling.LANCZOS), (bx, by))
                # 绿色人脸检测框
                fx0 = bx + int(crop_box[0] * bs)
                fy0 = by + int(crop_box[1] * bs)
                fx1 = bx + int((crop_box[0] + crop_box[2]) * bs)
                fy1 = by + int((crop_box[1] + crop_box[3]) * bs)
                d.rectangle([fx0, fy0, fx1, fy1], outline=(34, 197, 94, 255), width=4)
                # 绿色动态扫描线
                sy = by + int(((sub_k * 2.2) % 1.0) * bs)
                d.line([(bx, sy), (bx + bs, sy)], fill=(34, 197, 94, 240), width=5)
                # 识别特征数据卡（动态填入真实解析指标）
                tags = [f"✓ 人脸定位：{f_cn}", f"✓ 眼镜识别：{g_cn}（置信度 {g_conf}%）", "✓ 色阶提取：真实肤色 + 发色 + 上衣主色"]
                for i, tg in enumerate(tags):
                    ty = 1055 + i * 74
                    d.rounded_rectangle([120, ty, 920, ty + 58], radius=14, fill=(18, 26, 40, 235), outline=(34, 197, 94, 180), width=2)
                    d.text((150, ty + 12), tg, font=F_SM, fill=(236, 253, 245, 255))
            else:
                # 阶段 B：一图三版 3D 面部特写大比拼（64x -> 128x -> 256x 原图贴脸！）
                sub_k = (frac - 0.36) / 0.64
                if sub_k < 0.30:
                    cur_skin, badge, sub_lbl = skin_64, "版本 ① · 64×64 原版通用", "Java 官网 / 基岩版 / 网易版 直接上传"
                    col_b = (59, 130, 246)
                elif sub_k < 0.62:
                    cur_skin, badge, sub_lbl = skin_128, "版本 ② · 128×128 精绘高清", "16×16 精致五官 + 3D 立体悬浮眼镜"
                    col_b = (34, 197, 94)
                else:
                    cur_skin, badge, sub_lbl = skin_256, "版本 ③ · 256×256 原图贴脸", "神态高还原 + 1px 立体悬浮眼镜！"
                    col_b = (245, 158, 11)

                draw_centered_text(d, W // 2, 275, badge, F_LG, fill=(*col_b, 255), stroke_w=4)
                draw_centered_text(d, W // 2, 348, sub_lbl, F_SM, fill=(226, 232, 240, 255))

                # 头部大特写缓缓摆动展示 3D 浮空眼镜立体视差！
                yaw = 32.0 * math.sin(sub_k * math.pi * 3.0)
                im3d = render_minecraft_3d(cur_skin, width=380, height=390, yaw_deg=yaw, pitch_deg=6, dist=24.5, target_y=27.2, fov_deg=34, pose="idle", t_sec=lt, supersample=1).resize((760, 780), Image.Resampling.NEAREST)
                frame.alpha_composite(im3d, (150, 420))

                # 右上角同步展示对应 2D UV 贴图
                uv_s = cur_skin.resize((168, 168), Image.Resampling.NEAREST)
                d.rounded_rectangle([778, 430, 962, 636], radius=16, fill=(14, 18, 28, 235), outline=(*col_b, 255), width=3)
                frame.alpha_composite(uv_s, (786, 438))
                draw_centered_text(d, 870, 606, f"{cur_skin.width}×{cur_skin.height} UV", F_XS, fill=(226, 232, 240, 255))

        elif sid == "douyin":
            # 卡点快切：钻石战甲+王冠 -> 国潮新中式 -> 赛博风衣+耳机 -> 真实 Web 工作室 UI 截图！
            if frac < 0.72:
                sub = frac / 0.72
                if sub < 0.34:
                    frame = bg_cyan.copy()
                    sk, ttl, sub_t, ps = skin_armor, "★ 钻石战甲 + 黄金王冠", "MC 玩家 DNA 动了！独立 3D 外层护甲", "wave"
                elif sub < 0.67:
                    frame = bg_gold.copy()
                    sk, ttl, sub_t, ps = skin_hanfu, "★ 国潮新中式盘扣装", "玄黑朱红滚边 + 3D 立体方框眼镜", "walk"
                else:
                    frame = bg_cyan.copy()
                    sk, ttl, sub_t, ps = skin_cyber, "★ 赛博机能风 + 3D 耳机", "炭黑荧光青条纹 + 9 套穿搭盲盒随心换", "walk"
                d = ImageDraw.Draw(frame)
                draw_centered_text(d, W // 2, 275, ttl, F_LG, fill=(248, 250, 252, 255), stroke_w=4)
                draw_centered_text(d, W // 2, 348, sub_t, F_SM, fill=(250, 204, 21, 255))
                d.ellipse([270, 1085, 790, 1175], fill=(8, 12, 20, 185))
                yaw = -24 + ((sub * 3.0) % 1.0) * 68
                im3d = render_minecraft_3d(sk, width=340, height=390, yaw_deg=yaw, pitch_deg=9, dist=53, target_y=16.2, pose=ps, t_sec=lt * 1.3, supersample=1).resize((680, 780), Image.Resampling.NEAREST)
                frame.alpha_composite(im3d, (185, 405))
            else:
                # 展示真实 Web 3D 工作室界面（3D 画笔 + 9:16 录屏按钮 + 质检 100/100）
                frame = bg_hero.copy()
                d = ImageDraw.Draw(frame)
                draw_centered_text(d, W // 2, 275, "自带 3D 画笔 & 抖音一键出片", F_LG, fill=(250, 204, 21, 255), stroke_w=4)
                draw_centered_text(d, W // 2, 348, "直接在 3D 脸上涂像素 · 6 秒自动录 9:16 旋转视频", F_SM, fill=(226, 232, 240, 255))
                if ui_shot_img is not None:
                    sc_w = 940
                    sc_h = int(ui_shot_img.height * (sc_w / ui_shot_img.width))
                    shot_res = ui_shot_img.resize((sc_w, sc_h), Image.Resampling.LANCZOS)
                    y_ui = 445
                    d.rounded_rectangle([58, y_ui - 12, 58 + sc_w + 24, y_ui + sc_h + 12], radius=22, fill=(18, 24, 36, 255), outline=(59, 130, 246, 255), width=4)
                    frame.alpha_composite(shot_res, (70, y_ui))
                feats = ["● 3D 表面画笔 / 吸管 / 橡皮擦自由精修", "● 一键录 6 秒 9:16 抖音炫酷展示视频", "● 一键打包 64× / 128× / 256× 全套 ZIP"]
                for i, ft in enumerate(feats):
                    fy = 1095 + i * 70
                    d.rounded_rectangle([120, fy, 920, fy + 56], radius=14, fill=(18, 26, 42, 235), outline=(96, 165, 250, 200), width=2)
                    d.text((152, fy + 11), ft, font=F_SM, fill=(241, 245, 249, 255))

        else:  # cta
            frame = bg_gold.copy()
            d = ImageDraw.Draw(frame)
            draw_centered_text(d, W // 2, 275, "三步上手 · 永久免费开源", F_LG, fill=(250, 204, 21, 255), stroke_w=4)
            # GitHub 地址高亮栏
            d.rounded_rectangle([84, 355, 960, 435], radius=18, fill=(15, 21, 34, 245), outline=(250, 204, 21, 255), width=3)
            draw_centered_text(d, 522, 375, "github.com/deteluo-coder/mc-skin-forge", F_MONO, fill=(248, 250, 252, 255))

            steps_ui = [
                ("① 下载项目", "GitHub 下载 ZIP 解压到任意目录"),
                ("② 双击启动", "运行 install_and_run.bat 自动开网页"),
                ("③ 拖图导出", "拖入照片 1 秒生成 · 全版本直接导入"),
            ]
            for i, (st_t, st_d) in enumerate(steps_ui):
                sy = 475 + i * 136
                p_in = ease_out_back(min(1.0, max(0.0, (lt - i * 0.25) / 0.35)))
                ox = int((1.0 - p_in) * 80)
                d.rounded_rectangle([84 + ox, sy, 620 + ox, sy + 112], radius=18, fill=(18, 25, 38, 240), outline=(59, 130, 246, 220), width=2)
                d.text((110 + ox, sy + 16), st_t, font=F_MD, fill=(96, 165, 250, 255))
                d.text((110 + ox, sy + 64), st_d, font=F_XS, fill=(226, 232, 240, 255))

            # 右侧 3D 挥手道别角色
            im3d = render_minecraft_3d(skin_armor, width=205, height=280, yaw_deg=-22 + 12 * math.sin(lt * 2.0), pitch_deg=8, dist=54, target_y=16.5, pose="wave", t_sec=lt, supersample=1).resize((410, 560), Image.Resampling.NEAREST)
            frame.alpha_composite(im3d, (615, 455))

            # 底部全平台支持徽章 + 抖音互动引导
            d.rounded_rectangle([84, 935, 960, 1025], radius=18, fill=(18, 34, 28, 235), outline=(34, 197, 94, 240), width=3)
            draw_centered_text(d, 522, 962, "Java 国际版 · 手机基岩版 · 网易版 100% 兼容", F_SM, fill=(134, 239, 172, 255))

            d.rounded_rectangle([140, 1075, 904, 1185], radius=22, fill=(225, 29, 72, 245), outline=(253, 224, 71, 255), width=4)
            draw_centered_text(d, 522, 1106, "★ 点赞收藏 · 评论区扣【皮肤】领开源地址", F_MD, fill=(255, 255, 255, 255), stroke_w=2)

        # 叠加双行弹性字幕（非黑屏转场帧）
        if not (sid == "hook" and lt > seg["dur"] - 0.26):
            draw_subtitle_bar(frame, lt, seg["dur"], seg["subtitles"])

        rgb = frame.convert("RGB")
        if fi in sample_frames:
            rgb.resize((360, 640), Image.Resampling.LANCZOS).save(tmp_dir / f"check_{sample_frames[fi]}.png")

        assert proc.stdin is not None
        proc.stdin.write(rgb.tobytes())
        if (fi + 1) % 200 == 0 or fi == total_frames - 1:
            print(f"    已渲染 {fi + 1}/{total_frames} 帧 ({int((fi + 1) * 100 / total_frames)}%)", flush=True)

    assert proc.stdin is not None
    proc.stdin.close()
    ret = proc.wait()
    ff_log.close()
    if ret != 0:
        err_txt = (tmp_dir / "ffmpeg.log").read_text(encoding="utf-8", errors="ignore")
        raise RuntimeError(f"FFmpeg 编码失败 (code={ret}):\n{err_txt[-1200:]}")

    print(f"4/4 视频渲染完成！已保存至: {out_mp4} ({out_mp4.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
