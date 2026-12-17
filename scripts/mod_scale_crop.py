#!/usr/bin/env python3
"""模块 3 · 缩放裁剪：可选 RelayVSR 前置放大 + Lanczos 缩放/居中裁切 + 交付编码。

输入：任意视频；不指定 --video 时优先用该 tag 质检后的 qc_video，否则用母版 master.mp4。
输出：out/<tag>_final.mp4（默认 1080x1920 竖版 / 1920x1080 横版，按源视频方向自动选择）。
本模块不做画面质检；需要检查时请回到第二步（画面质检修复）单独运行。

可选 --relayvsr x2|x4：先用 tela 的 RelayVSR 模型放大，再按 --target 做 Lanczos 缩放和
居中裁切。detail / interval / quant 可单独指定；VAE 由 tela 按 x2/x4 自动匹配对应 Flash VAE，
显存预算使用默认自动。

--target 可显式指定 1080x1920、1920x1080 或任意 宽x高；后续想加别的缩放算法/裁剪策略，
只改这个模块即可。--out 未写 .mp4 会自动补全；给目录或以斜杠结尾时写入该目录的默认文件名。
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

from film_common import (OUT, ensure_work, ffprobe_wh, load_meta,
                         fmt_duration, log_detail, log_info,
                         resolve_meta_video, run_with_heartbeat, sh,
                         tag_from_video, update_meta)
import model_settings

TELA = "tela"
MODELS = (os.environ.get("COMFYUI_MODELS")
          or os.environ.get("TELA_MODELS") or "")

# RelayVSR 会把整段原生输出帧缓冲放在主机内存里：
#   GiB = 帧数 × (源宽×倍率) × (源高×倍率) × 3 / 1024^3
# 本机实测：x4 15s/360 帧约 8.4 GiB 输出缓冲时峰值显存已达 11.94/12 GiB；
# x2 136s/3269 帧约 19.1 GiB 输出缓冲可正常完成；x4 136s/76.3 GiB 长时间无进展。
# 预留安全余量后，超过下面的整段输出缓冲上限就不启动。
RELAY_MEMORY_LIMITS_GIB = {"x2": 24.0, "x4": 8.0}


def _probe_video_frames(path):
    """返回 (视频帧数, fps)；用包计数，不逐帧解码。"""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets,avg_frame_rate,r_frame_rate:format=duration",
         "-of", "json", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
        errors="replace")
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "ffprobe 读取视频帧数失败").strip())
    j = json.loads(r.stdout or "{}")
    streams = j.get("streams") or []
    if not streams:
        raise RuntimeError("未找到视频流")
    st = streams[0]

    def _rate(v):
        try:
            if "/" in str(v):
                a, b = str(v).split("/", 1)
                return float(a) / float(b) if float(b) else 0.0
            return float(v)
        except (TypeError, ValueError, ZeroDivisionError):
            return 0.0

    fps = _rate(st.get("avg_frame_rate")) or _rate(st.get("r_frame_rate"))
    try:
        frames = int(st.get("nb_read_packets") or st.get("nb_frames") or 0)
    except (TypeError, ValueError):
        frames = 0
    duration = 0.0
    try:
        duration = float((j.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        pass
    if frames <= 0 and duration > 0 and fps > 0:
        frames = int(round(duration * fps))
    if fps <= 0 and duration > 0 and frames > 0:
        fps = frames / duration
    if frames <= 0 or fps <= 0:
        raise RuntimeError("无法确定视频帧数或帧率")
    return frames, fps


def relay_memory_preflight(video, scale, wh=None):
    """启动前估算 RelayVSR 整段输出帧缓冲；返回 ok/message/advice 等。"""
    scale = str(scale or "").strip().lower()
    if scale not in RELAY_MEMORY_LIMITS_GIB:
        raise ValueError(f"未知 RelayVSR 倍率: {scale}")
    sw, sh = wh if wh else ffprobe_wh(video)
    frames, fps = _probe_video_frames(video)
    factor = int(scale[1:])
    nw, nh = sw * factor, sh * factor
    frame_bytes = nw * nh * 3
    need_bytes = frames * frame_bytes
    gib = 1024 ** 3
    need_gib = need_bytes / gib
    limit = RELAY_MEMORY_LIMITS_GIB[scale]
    limit_bytes = limit * gib
    limit_frames = int(limit_bytes // frame_bytes)
    limit_sec = limit_frames / fps

    info = {
        "ok": need_bytes <= limit_bytes,
        "scale": scale,
        "source_width": sw, "source_height": sh,
        "frames": frames, "fps": round(fps, 3),
        "native_width": nw, "native_height": nh,
        "native_out_gib": round(need_gib, 2),
        "limit_gib": limit,
        "limit_seconds": round(limit_sec, 1),
        "suggested_scale": "", "message": "", "advice": "",
    }
    calc = (f"{frames} 帧 × {nw}×{nh} × 3 字节，约 {fmt_duration(frames / fps)}，"
            f"整段输出帧缓冲约 {need_gib:.2f} GiB")
    if info["ok"]:
        info["message"] = (f"RelayVSR {scale} 内存预检通过：{calc}；"
                           f"未超过 {scale} 安全上限 {limit:g} GiB。")
        return info

    info["message"] = (f"RelayVSR {scale} 内存预检未通过：{calc}，"
                       f"超过 {scale} 安全上限 {limit:g} GiB"
                       f"（当前分辨率约 {fmt_duration(limit_sec)}以内）。未启动。")
    if scale == "x4":
        x2_need = need_gib / 4.0
        x2_limit = RELAY_MEMORY_LIMITS_GIB["x2"]
        if x2_need <= x2_limit:
            info["suggested_scale"] = "x2"
            info["advice"] = (f"建议改用 x2：本片约需 {x2_need:.2f} GiB，低于 x2 安全上限 "
                              f"{x2_limit:g} GiB（同规格 136 秒片实测 5 分 45 秒可完成）。"
                              f"如果一定要用 x4，请先剪到约 {fmt_duration(limit_sec)}以内。")
        else:
            info["advice"] = (f"本片 x2 也约需 {x2_need:.2f} GiB，超过 x2 安全上限。"
                              "请先剪短，或关闭 RelayVSR 直接用 Lanczos 缩放。")
    else:
        info["advice"] = (f"建议先剪到约 {fmt_duration(limit_sec)}以内，"
                          "或关闭 RelayVSR 直接用 Lanczos 缩放。")
    return info


def build_parser():
    ap = argparse.ArgumentParser(description="缩放裁剪模块")
    ap.add_argument("--video", default="", help="输入视频；留空用 --tag 的质检/生成产物")
    ap.add_argument("--tag", default="", help="产物 tag（决定默认输入与输出文件）")
    ap.add_argument("--out", default="",
                    help="输出路径，默认 out/<tag>_final.mp4；未写 .mp4 会自动补全，"
                         "只写文件名时默认放 out/，以斜杠结尾或指向目录时写入该目录/<tag>_final.mp4")
    ap.add_argument("--target", default="auto",
                    help="目标尺寸：auto（按源视频方向选 1080x1920/1920x1080）或 宽x高")
    ap.add_argument("--relayvsr", default="off",
                    help="可选前置 RelayVSR 放大：off（默认）/ x2 / x4")
    ap.add_argument("--relayvsr-detail", type=float, default=1.0,
                    help="RelayVSR detail 细节强度（0~1，默认 1.0）")
    ap.add_argument("--relayvsr-interval", type=int, default=15,
                    help="RelayVSR interval 关键帧间隔（≥1，默认 15）")
    ap.add_argument("--relayvsr-quant", default="auto", choices=("auto", "int8"),
                    help="RelayVSR 权重精度（当前 INT8 权重：auto 或 int8）")
    ap.add_argument("--relayvsr-model", default="",
                    help="RelayVSR 主模型完整路径（模型路径设置提供；为空时旧行为用 relayvsr-xN 别名）")
    ap.add_argument("--relayvsr-vae", default="",
                    help="RelayVSR Flash VAE 完整路径（模型路径设置提供）")
    ap.add_argument("--tela", default=TELA, help="tela 可执行文件")
    ap.add_argument("--models", default=MODELS, help="ComfyUI models 根目录")
    return ap


def relay_config(args):
    """读取并校验 RelayVSR 参数；返回 None 表示不启用。"""
    scale = str(getattr(args, "relayvsr", "off") or "off").strip().lower()
    if scale in ("", "off", "none", "0"):
        return None
    if scale not in ("x2", "x4"):
        sys.exit("RelayVSR 倍率只能是 x2 或 x4（关闭用 off）")
    try:
        detail = float(getattr(args, "relayvsr_detail", 1.0))
    except (TypeError, ValueError):
        sys.exit("RelayVSR detail 必须是 0~1 的数字")
    if not math.isfinite(detail) or not 0.0 <= detail <= 1.0:
        sys.exit("RelayVSR detail 必须在 0~1 之间")
    try:
        interval_f = float(getattr(args, "relayvsr_interval", 15))
        if not math.isfinite(interval_f) or not interval_f.is_integer():
            raise ValueError
        interval = int(interval_f)
    except (TypeError, ValueError):
        sys.exit("RelayVSR interval 必须是整数")
    if interval < 1:
        sys.exit("RelayVSR interval 必须 ≥ 1")
    quant = str(getattr(args, "relayvsr_quant", "auto") or "auto").strip().lower()
    if quant not in ("auto", "int8"):
        sys.exit("RelayVSR 权重精度只支持 auto 或 int8（当前 x2/x4 权重为 INT8 预量化权重）")
    model = str(getattr(args, "relayvsr_model", "") or "").strip()
    vae = str(getattr(args, "relayvsr_vae", "") or "").strip()
    if not model or not vae:
        saved = model_settings.load_model_paths()
        model = model or str(saved.get(f"relay_{scale}_model", "") or "").strip()
        vae = vae or str(saved.get(f"relay_{scale}_vae", "") or "").strip()
    return {
        "scale": scale, "detail": detail, "interval": interval,
        "quant": quant,
        "model": os.path.normpath(model).replace("\\", "/") if model else "",
        "vae": os.path.normpath(vae).replace("\\", "/") if vae else "",
    }


def relay_upscaler_spec(rc):
    """拼出 tela --upscaler 的 RelayVSR 规格。"""
    model = str(rc.get("model") or "").strip()
    if model:
        # 显式模型路径时同时给出倍率，避免 Tela 再从文件名猜倍率。
        parts = [model, f"x{str(rc['scale']).lstrip('x')}"]
        vae = str(rc.get("vae") or "").strip()
        if vae:
            parts.append(f"vae={vae}")
    else:
        parts = [f"relayvsr-{rc['scale']}"]
    parts += [f"detail={rc['detail']:g}", f"interval={rc['interval']}"]
    if rc["quant"] == "int8":
        parts.append("quant=int8")
    return ":".join(parts)


def build_relay_cmd(tela, rc, video, out):
    """独立放大已有视频；中间文件用无损 yuv444p，之后再做交付编码。"""
    cmd = [tela, "render", "-i", video, "--upscaler", relay_upscaler_spec(rc),
           "--crf", "0", "--pix-fmt", "yuv444p", "-o", out]
    return cmd


def run_relayvsr(args, rc, video, work, step, total):
    tela = str(getattr(args, "tela", TELA) or TELA)
    if not os.path.isfile(tela):
        sys.exit(f"tela 不存在: {tela}")
    models = str(getattr(args, "models", MODELS) or MODELS)
    out = os.path.join(work, f"relayvsr_{rc['scale']}.mp4")
    if os.path.exists(out):
        os.remove(out)
    print(f"[{step}/{total}] RelayVSR 前置放大：{rc['scale']} 模型", flush=True)
    vae_label = (f"指定 Flash VAE {os.path.basename(rc['vae'])}"
                 if rc.get("vae") else "未指定 Flash VAE（旧版按别名自动匹配）")
    log_info(f"参数：detail={rc['detail']:g}，interval={rc['interval']}，"
             f"quant={rc['quant']}；倍率 {rc['scale']} → {vae_label}；显存自动")
    log_detail(f"tela upscaler 规格：{relay_upscaler_spec(rc)}")
    log_info(f"输入：{video}")
    log_info(f"中间输出：{out}（crf0 + yuv444p，之后再做 Lanczos 缩放）")
    t0 = time.time()
    env = dict(os.environ)
    if models:
        env["COMFYUI_MODELS"] = models
    rc_code = run_with_heartbeat(
        build_relay_cmd(tela, rc, video, out),
        label=f"RelayVSR {rc['scale']} 放大",
        env=env)
    if rc_code != 0:
        sys.exit(f"RelayVSR 放大失败（退出码 {rc_code}）")
    if not os.path.isfile(out):
        sys.exit(f"RelayVSR 未生成预期输出: {out}")
    uw, uh = ffprobe_wh(out)
    log_info(f"RelayVSR 完成，耗时 {fmt_duration(time.time() - t0)}；"
             f"输出 {uw}x{uh}，文件 {out}")
    return out, uw, uh


def relay_meta(rc, out, uw, uh):
    return {
        "enabled": True, "model": f"relayvsr-{rc['scale']}", "scale": rc["scale"],
        "upscaler": relay_upscaler_spec(rc), "detail": rc["detail"],
        "interval": rc["interval"], "quant": rc["quant"], "intermediate": out,
        "intermediate_size": f"{uw}x{uh}",
    }


def resolve_input(args):
    if args.video:
        video = os.path.abspath(args.video)
        if not os.path.isfile(video):
            sys.exit(f"输入视频不存在: {args.video}")
        tag = args.tag or tag_from_video(video)
        return tag, video, load_meta(tag)
    if not args.tag:
        sys.exit("缺少 --tag 或 --video：请指定输入视频，或指定已有产物的 tag")
    meta = load_meta(args.tag)
    video, _key = resolve_meta_video(meta, ["qc_video", "master"])
    if not video:
        sys.exit(f"未找到 tag={args.tag} 的可用视频，请先运行生成模块，或显式指定 --video")
    return args.tag, video, meta


def resolve_target(target, video):
    sw, sh_ = ffprobe_wh(video)
    target = (target or "auto").strip().lower()
    if target == "auto":
        return (1080, 1920) if sh_ >= sw else (1920, 1080)
    m = re.fullmatch(r"(\d+)x(\d+)", target)
    if not m:
        sys.exit(f"目标尺寸格式错误: {target}（应为 auto 或 宽x高）")
    tw, th = int(m.group(1)), int(m.group(2))
    if tw <= 0 or th <= 0 or tw % 2 or th % 2:
        sys.exit(f"目标尺寸 {tw}x{th} 非法：宽高需为正偶数（yuv420p 编码要求）")
    return tw, th


def resolve_output(out, tag):
    """规范化输出路径：无 .mp4 自动补全；仅文件名时放 out/；目录则写入默认文件名。"""
    raw = (out or "").strip()
    if not raw:
        return os.path.join(OUT, f"{tag}_final.mp4")
    path = os.path.abspath(raw)
    if os.path.isdir(path) or raw.endswith(("/", "\\")):
        return os.path.join(path, f"{tag}_final.mp4")
    if not os.path.isabs(raw) and os.path.dirname(raw) == "":
        path = os.path.join(OUT, raw)
    if not path.lower().endswith(".mp4"):
        path += ".mp4"
    return path


def run(args):
    t_all = time.time()
    tag, video, meta = resolve_input(args)
    work = ensure_work(tag)
    rc = relay_config(args)
    total = (1 if rc else 0) + 1
    sw, sh_ = ffprobe_wh(video)
    tw, th = resolve_target(args.target, video)
    out = resolve_output(getattr(args, "out", ""), tag)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    print(f"\n=== ③ 缩放裁剪模块开始｜tag={tag}｜{time.strftime('%H:%M:%S')} ===", flush=True)
    log_info(f"输入视频：{video}（{sw}x{sh_}）")
    target_mode = "自动按源方向" if (args.target or "auto").strip().lower() == "auto" else "手动指定"
    log_info(f"目标分辨率：{tw}x{th}（{target_mode}）")
    if rc:
        log_info(f"RelayVSR：已启用 → relayvsr-{rc['scale']}；"
                 f"detail={rc['detail']:g}，interval={rc['interval']}，quant={rc['quant']}")
        try:
            preflight = relay_memory_preflight(video, rc["scale"], (sw, sh_))
        except Exception as e:
            log_info(f"RelayVSR 内存预检无法读取视频信息，跳过：{e}")
        else:
            if not preflight["ok"]:
                msg = preflight["message"] + " " + preflight["advice"]
                log_info(msg)
                print(msg, flush=True)
                sys.exit(msg)
            log_info(preflight["message"])
    else:
        log_info("RelayVSR：未启用 → 直接做 Lanczos 缩放 + 居中裁切")
    log_info(f"输出文件：{out}")
    if (getattr(args, "out", "") or "").strip() and \
            os.path.abspath(args.out) != out:
        log_info(f"输出路径自动规范化：{args.out} → {out}")

    step = 0
    encode_src = video
    relay_info = None
    if rc:
        step += 1
        encode_src, uw, uh = run_relayvsr(args, rc, video, work, step, total)
        relay_info = relay_meta(rc, encode_src, uw, uh)

    step += 1
    print(f"[{step}/{total}] Lanczos 缩放裁剪编码 → {tw}x{th}", flush=True)
    log_info(f"输入：" + ("RelayVSR 中间文件 " if rc else "原始视频 ") +
             f"{os.path.basename(encode_src)}；原始尺寸 {sw}x{sh_}")
    log_info("处理：Lanczos 缩放到覆盖目标，再居中裁切到目标分辨率")
    log_info("编码：H.264 crf16 / medium，AAC 192k，yuv420p，faststart")
    vf = (f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags=lanczos,"
          f"crop={tw}:{th}")
    t0 = time.time()
    r = sh(["ffmpeg", "-y", "-v", "warning", "-i", encode_src, "-vf", vf,
            "-c:v", "libx264", "-crf", "16", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", out])
    if r.returncode != 0:
        sys.exit("缩放裁剪编码失败")
    log_info(f"缩放裁剪完成，耗时 {fmt_duration(time.time() - t0)}；"
             f"输出 {out}（{os.path.getsize(out)/1e6:.0f} MB）")

    arts = dict(meta.get("artifacts") or {})
    arts["final"] = out
    update_meta(tag, artifacts=arts, final_qc=None,
                delivery={"source": video, "target": f"{tw}x{th}",
                          "relayvsr": relay_info})
    log_info(f"交付完成，总耗时 {fmt_duration(time.time() - t_all)}；最终视频：{out}")
    print(f"\n=== 产物: {out} ===", flush=True)
    return out


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
