#!/usr/bin/env python3
"""模块 1 · 生成：音频预处理 + 参考图/时间线 + 持续画窗口渲染。

两种模式：
  1. 传统单段：--image + --audio + --prompt（可选 --first-frame）
  2. 时间线分段：额外传 --timeline timeline.json
     - 每个打点位置可带参考图，并可按位置勾选首帧/尾帧
     - 按合规切点拆分音频；按起点/首帧、尾帧/结束拆持续画窗口
     - 每个窗口一次 tela --shots 调用；未勾选首尾帧的打点用上一段尾帧接续
     - 各窗口渲染完成后自动合并为一个无损母版

输出：out/film_<tag>_work/master.mp4（--probe 只渲首窗到 out/<tag>_probe.mp4）
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time

import render as render_mod
import model_settings
from film_common import (BASE_PX, FPS, HERE, OUT, SEC_PER_FRAME_768,
                         WINDOW_FRAMES, WINDOW_OVERLAP, build_render_seams,
                         clean_generate_process, effective_segments, ensure_work,
                         ffprobe_duration, ffprobe_wh, first_end_index,
                         first_start_index, fmt_duration, grid_frames, load_meta,
                         log_detail, log_info,
                         normalize_selflift_scale, normalize_tag, plan_timeline,
                         selflift_target_size, sha256_file, sh, update_meta)

_MODELS = (os.environ.get("COMFYUI_MODELS")
           or os.environ.get("TELA_MODELS") or "")
SELFLIFT_WEIGHT = os.environ.get("TELA_SELFLIFT_WEIGHT") or ""


def prep_audio(args, work, frames, start_frame=0):
    need = frames / FPS
    start_s = max(0, int(start_frame)) / FPS
    dst = os.path.join(work, "audio_full.wav")
    if start_frame > 0:
        af = (f"atrim=start={start_s:.6f},asetpts=PTS-STARTPTS,"
              f"apad=whole_dur={need:.4f}")
    else:
        af = f"apad=whole_dur={need:.4f}"
    print(f"[1/3] 音频预处理：准备 {need:.4f} 秒（{frames} 帧）的生成音轨", flush=True)
    log_info(f"输入音频：{args.audio}")
    if start_frame > 0:
        log_info(f"按时间线开始点从 {start_s:.3f} 秒截头，再补齐到 {need:.4f} 秒")
    else:
        log_info(f"从音频开头取用，不足 {need:.4f} 秒的部分用静音补齐")
    log_info("正在抽取音频并编码为 WAV…")
    r = sh(["ffmpeg", "-y", "-v", "error", "-i", args.audio,
            "-af", af, "-t", f"{need:.4f}",
            "-c:a", "pcm_s16le", dst])
    if r.returncode != 0:
        sys.exit("音频预处理失败")
    log_info(f"音频预处理完成：{dst}")
    return dst


def prep_image(args, work):
    """传统单段模式的参考图预处理（保持原有行为）。"""
    sw, sh_ = (int(x) for x in args.size.lower().split("x"))
    if sw % 32 or sh_ % 32:
        sys.exit(f"非法尺寸 {args.size}：边长必须是 32 的倍数")
    print("[2/3] 参考图预处理", flush=True)
    if not args.first_frame:
        log_info("未指定首帧：参考图不缩放，直接使用原图（模型按输出面积等比缩放）")
        log_info(f"参考图：{args.image}")
        return args.image
    w, h = ffprobe_wh(args.image)
    dst = os.path.join(work, "ref.png")
    if (w, h) == (sw, sh_):
        shutil.copyfile(args.image, dst)
        log_info(f"参考图已是 {sw}x{sh_}，直接复制到 {dst}")
    else:
        log_info(f"首帧模式：参考图 {w}x{h} → {sw}x{sh_}（Lanczos）")
        r = sh(["ffmpeg", "-y", "-v", "error", "-i", args.image,
                "-vf", f"scale={sw}:{sh_}:flags=lanczos", dst])
        if r.returncode != 0:
            sys.exit("参考图缩放失败")
        log_info(f"参考图预处理完成：{dst}")
    return dst


def _render_extra(args):
    spark = render_mod.normalize_spark(getattr(args, "spark", "on"))
    if getattr(args, "_selflift", None):
        # SelfLift 的 split 模式（S1+S2）不能与窗口同用
        return f"--spark {spark} --spark-reblock-reuse off --crf 0 --pix-fmt yuv444p"
    return (f"--window-frames {WINDOW_FRAMES} --window-overlap {WINDOW_OVERLAP} "
            "--window-blend warmup:2:5 "
            f"--spark {spark} --spark-reblock-reuse off --crf 0 --pix-fmt yuv444p")


def _selflift_render_args(args):
    slf = getattr(args, "_selflift", None)
    if not slf:
        return []
    weight = slf["weight"].replace("\\", "/")
    return ["--steps", str(slf["s1"] + slf["s2"]),
            "--latent-upscaler",
            f"{weight}:{slf['s1']}+{slf['s2']}:size={slf['target']}"]


def _render_profile_args(args):
    out = ["--model-quant", render_mod.resolved_main_quant(args),
           "--language-quant", render_mod.resolved_language_quant(args),
           "--spark", getattr(args, "spark", "on")]
    for attr, flag in (("h3_model", "--h3-model"),
                       ("h3_text_encoder", "--h3-text-encoder"),
                       ("h3_video_vae", "--h3-video-vae"),
                       ("h3_audio_vae", "--h3-audio-vae")):
        value = getattr(args, attr, "")
        if value:
            out += [flag, value]
    return out


def _shots_cmd(args, shots_file, out_path):
    """一个持续画窗口 = 一次 tela --shots 调用（同一窗口内引擎常驻）。"""
    cmd = [sys.executable, os.path.join(HERE, "render.py"),
           "--shots-file", shots_file, "-o", out_path,
           "--size", args.size, "--seed", str(args.seed),
           "--extra", _render_extra(args)]
    cmd += _render_profile_args(args)
    cmd += _selflift_render_args(args)
    # tela 不覆盖已存在文件，会自动改名；先删旧文件，保证写到窗口预期路径
    if os.path.exists(out_path):
        os.remove(out_path)
    return cmd


def _timeline_windows(boundaries):
    """按首尾帧把一个有效时间线拆成持续画窗口。

    起点 / 首帧开启窗口，尾帧 / 结束关闭窗口；边界上只勾了其中一边也会切开。
    中间两边都没勾的打点不切，作为窗口内部接续 shot。
    """
    n = len(boundaries) - 1
    if n <= 0:
        return []
    windows = []
    start = 0
    for j in range(1, n):
        if boundaries[j].get("first") or boundaries[j].get("last"):
            windows.append((start, j))
            start = j
    windows.append((start, n))
    return windows


_PICTURE_TAG = re.compile(r"<Picture\s+(\d+)>", re.IGNORECASE)


def _window_base_reference(boundary):
    """每个持续画窗口的唯一参考图：只用窗口起点的那张图。

    窗口内部未勾选首/尾帧的打点不再带参考图：它们只负责提示词/时长，画面由
    --shots 的 chain（上一段尾帧自动接到下一段首帧）承接。
    """
    return [boundary["image"]]


def _picture_refs_out_of_range(text, count):
    """返回提示词里引用但当前窗口没有对应编号的 <Picture N>。"""
    return sorted({int(m) for m in _PICTURE_TAG.findall(text or "")
                   if int(m) < 1 or int(m) > count})


def _window_shots(args, boundaries, segments, a, b, visual_specs, wavs, base_prompt):
    """把一个持续画窗口内的段转成 tela --shots storyboard。

    窗口首 shot 使用起点/首帧锚点（没有就明确 none），窗口内后续 shot 用 chain 接续，
    窗口末 shot 有尾帧/结束锚点时使用它。
    """
    fwd = lambda p: os.path.normpath(p).replace("\\", "/")  # noqa: E731
    shots = []
    for i in range(a, b):
        frames = segments[i]["frames"]
        seg_prompt = (boundaries[i].get("prompt") or "").strip()
        shot = {"prompt": seg_prompt or base_prompt, "frames": int(frames),
                "seed": args.seed, "ref": list(visual_specs) + [fwd(wavs[i])]}
        if i == a:
            shot["chain"] = False
            if boundaries[a].get("first") and boundaries[a].get("prep"):
                shot["first_frame"] = fwd(boundaries[a]["prep"])
            else:
                shot["first_frame"] = "none"
        else:
            shot["chain"] = True
        if i == b - 1 and boundaries[b].get("last") and boundaries[b].get("prep"):
            shot["last_frame"] = fwd(boundaries[b]["prep"])
        shots.append(shot)
    return shots


RESUME_FORMAT = 3
RESUME_MANIFEST = "resume.json"


def _resume_global(args, boundaries, tag):
    """续跑兼容性的全局部分：生成设置 + 输入媒体内容指纹。"""
    slf = getattr(args, "_selflift", None)
    media = {}
    paths = [args.audio] + [b.get("image") for b in boundaries]
    seen = set()
    for p in paths:
        if not p:
            continue
        ap = os.path.abspath(p)
        k = os.path.normcase(ap)
        if k in seen:
            continue
        seen.add(k)
        try:
            media[k] = {"path": ap, "sha256": sha256_file(ap),
                        "size": os.path.getsize(ap)}
        except OSError:
            media[k] = {"path": ap, "error": "missing"}
    return {
        "format": RESUME_FORMAT,
        "tag": tag,
        "size": args.size,
        "seed": int(args.seed),
        "render_profile": render_mod.profile_for(args, _MODELS),
        "selflift": dict(slf) if slf else None,
        "window_frames": WINDOW_FRAMES,
        "window_overlap": WINDOW_OVERLAP,
        "window_blend": "warmup:2:5",
        "render_extra": _render_extra(args),
        "selflift_args": _selflift_render_args(args),
        "media": {k: media[k] for k in sorted(media)},
    }


def _window_key(global_meta, shots):
    blob = json.dumps({"global": global_meta, "shots": shots},
                      ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _write_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _read_resume_manifest(windir):
    try:
        with open(os.path.join(windir, RESUME_MANIFEST), encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("windows"), list):
        return None
    if doc.get("format") != RESUME_FORMAT:
        return None
    return doc


def _storyboard_matches(path, shots):
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("shots") == shots


def _norm_path(p):
    return os.path.normpath(str(p)).replace("\\", "/").lower()


def _norm_prompt(p):
    return (p or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _legacy_option_map(options):
    out = {}
    for o in options or []:
        if "=" in o:
            k, v = o.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _legacy_quant_map(options):
    """解析可重复的 --quant dit=... --quant text=...；普通 option map 会互相覆盖。"""
    out = {}
    for o in options or []:
        if "=" not in o:
            continue
        k, v = o.split("=", 1)
        if k.strip().lower() != "quant" or "=" not in v:
            continue
        part, val = v.split("=", 1)
        out[part.strip().lower()] = val.strip().lower()
    return out


def _legacy_part_matches(part, args, shot):
    """旧版 segments/partN.mp4 是否就是当前这个单 shot 窗口的产物。"""
    if getattr(args, "_selflift", None):
        return False
    r = sh(["ffprobe", "-v", "error", "-show_entries", "format_tags=comment",
            "-of", "json", part], capture_output=True, text=True,
           encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return False
    try:
        doc = json.loads(r.stdout)
        meta = json.loads(doc["format"]["tags"]["comment"])
    except (ValueError, KeyError, TypeError):
        return False
    try:
        sw, sh_ = (int(x) for x in args.size.lower().split("x"))
        opt = _legacy_option_map(meta.get("options"))
        quant = _legacy_quant_map(meta.get("options"))
        want_profile = render_mod.profile_for(args, _MODELS)
        want_model = os.path.basename(want_profile["checkpoint"]).lower()
        if str(meta.get("model") or "").lower() != want_model:
            return False
        if quant.get("dit") != want_profile["dit_quant"]:
            return False
        if quant.get("text") != want_profile["text_quant"]:
            return False
        want_spark = want_profile["spark"]
        got_spark = str(opt.get("spark", "off")).lower()
        if want_spark == "on" and got_spark not in ("on", "1", "true"):
            return False
        if want_spark == "off" and got_spark not in ("off", "0", "false", ""):
            return False
        if int(meta.get("seed", -1)) != int(args.seed):
            return False
        if (int(meta.get("width", 0)), int(meta.get("height", 0))) != (sw, sh_):
            return False
        if int(meta.get("frames", 0)) != int(shot["frames"]):
            return False
        if _norm_prompt(meta.get("prompt")) != _norm_prompt(shot["prompt"]):
            return False
        want_refs = sorted(_norm_path(x) for x in shot["ref"])
        got_refs = sorted(_norm_path(x) for x in (meta.get("refs") or []))
        if got_refs != want_refs:
            return False
        for key in ("window-frames", "window-overlap", "window-blend"):
            if opt.get(key) != str({"window-frames": WINDOW_FRAMES,
                                    "window-overlap": WINDOW_OVERLAP,
                                    "window-blend": "warmup:2:5"}[key]):
                return False
        if opt.get("spark-reblock-reuse", "on") != "off":
            return False
        if opt.get("steps") != "4":
            return False
        for field, optkey in (("first_frame", "first-frame"),
                              ("last_frame", "last-frame")):
            want = shot.get(field, "none")
            got = opt.get(optkey, "none").lower()
            if want in ("", "none", "off"):
                if got not in ("none", "off", ""):
                    return False
            elif got in ("none", "off", "") or _norm_path(got) != _norm_path(want):
                return False
        if opt.get("latent-upscaler"):
            return False
        return True
    except (TypeError, ValueError, AttributeError):
        return False


def _render_cmd(args, ref, audio, out_master, frames, first_frame="",
                last_frame="", prompt=""):
    extra = _render_extra(args)
    cmd = [sys.executable, os.path.join(HERE, "render.py"),
           "--image", ref, "--audio", audio, "--frames", frames,
           "--size", args.size, "--prompt", prompt or args.prompt, "--seed", args.seed,
           "--extra", extra, "-o", out_master]
    cmd += _render_profile_args(args)
    if first_frame:
        cmd += ["--first-frame", first_frame]
    if last_frame:
        cmd += ["--last-frame", last_frame]
    cmd += _selflift_render_args(args)
    # tela 不覆盖已存在文件，会自动改名成 *_00001.mp4；先删旧文件，保证写到预期路径
    if os.path.exists(out_master):
        os.remove(out_master)
    return cmd


def _render_entry(args, segments, frames, probe=False):
    """写入 meta.renders 的渲染信息，供质检定位真实接缝。"""
    windowed = not getattr(args, "_selflift", None)
    return {
        "mode": "selflift" if not windowed else "window",
        "window_frames": WINDOW_FRAMES if windowed else 0,
        "window_overlap": WINDOW_OVERLAP if windowed else 0,
        "frames": int(frames),
        "probe": bool(probe),
        "seams": [] if probe else build_render_seams(segments, windowed=windowed),
    }


def _est_min(args, frames):
    px = int(args.size.split("x")[0]) * int(args.size.split("x")[1])
    return SEC_PER_FRAME_768 * (px / BASE_PX) * frames / 60


def render(args, ref, audio, out_master, frames):
    mode = "SelfLift 渲染" if getattr(args, "_selflift", None) else "窗口化渲染"
    print(f"[3/3] {mode}：{frames} 帧 / {frames/FPS:.2f} 秒 @ {args.size}", flush=True)
    log_info(f"粗估耗时 {_est_min(args, frames):.0f} 分钟；实际进度见下方 tela 日志和心跳")
    log_info(f"参考图：{os.path.basename(ref)}；音频：{os.path.basename(audio)}；"
             f"输出：{out_master}")
    if getattr(args, "_selflift", None):
        log_info("SelfLift split 模式：不启用窗口")
    else:
        log_info(f"窗口化：每窗 {WINDOW_FRAMES} 帧，重叠 {WINDOW_OVERLAP} 帧")
    t0 = time.time()
    cmd = _render_cmd(args, ref, audio, out_master, frames,
                      first_frame=args.first_frame)
    r = sh(cmd)
    if r.returncode != 0 or not os.path.exists(out_master):
        sys.exit("渲染失败（检查上游 stderr）")
    log_info(f"渲染阶段完成，实耗 {fmt_duration(time.time() - t0)}；输出：{out_master}")
    return out_master


def build_parser():
    ap = argparse.ArgumentParser(description="生成模块：音频 + 参考图 + 提示词 -> 无损母版")
    ap.add_argument("--image", required=True, help="开始位置的参考图（必填，Picture 1）")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--first-frame", default="",
                    help="传统单段模式的首帧图（时间线模式由 --timeline 指定）")
    ap.add_argument("--timeline", default="",
                    help="时间线 JSON：打点参考图与首尾帧勾选，见 docs/sop.md")
    ap.add_argument("--size", default="544x960")
    ap.add_argument("--selflift", action="store_true",
                    help="启用 SelfLift（latent upscaler split 模式，不启用窗口）")
    ap.add_argument("--selflift-s1", type=int, default=3, help="SelfLift 底段步数")
    ap.add_argument("--selflift-s2", type=int, default=2, help="SelfLift 抬升段步数")
    ap.add_argument("--selflift-scale", type=float, default=1.5,
                    help="SelfLift 放大倍率（1~2，按 0.1 步进）")
    ap.add_argument("--selflift-weight", default=SELFLIFT_WEIGHT)
    ap.add_argument("--model-quant", type=render_mod.normalize_main_quant,
                    choices=tuple(render_mod.DIT_QUANTS),
                    default=render_mod.DEFAULT_MAIN_QUANT,
                    help="主模型精度：int4-w4a4 / int4-w4a8 共用同一份 INT4 权重，"
                         "仅运行时激活量化不同；int8 使用 INT8；旧值 int4 等同 int4-w4a4")
    ap.add_argument("--language-quant", "--voice-quant", dest="language_quant",
                    choices=("int4", "int8"), default="int4",
                    help="语言模型(Qwen3VL 文本编码器)精度：int4 使用 W4A8（旧名 --voice-quant 兼容）")
    ap.add_argument("--h3-model", default="",
                    help="H3 主模型完整路径（工作台模型路径设置提供）")
    ap.add_argument("--h3-text-encoder", default="",
                    help="H3 文本/参考编码器完整路径（设置界面提供）")
    ap.add_argument("--h3-video-vae", default="",
                    help="H3 视频 VAE 完整路径（设置界面提供）")
    ap.add_argument("--h3-audio-vae", default="",
                    help="H3 音频 VAE 完整路径（设置界面提供）")
    ap.add_argument("--spark", choices=("on", "off"), default="on",
                    help="Spark 稀疏注意力（默认开启）")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--tag", default="")
    ap.add_argument("--probe", action="store_true",
                    help="只渲首窗 124 帧供人工确认，不进后续模块")
    ap.add_argument("--out", default="", help="母版输出路径（默认 out/film_<tag>_work/master.mp4）")
    ap.add_argument("--resume", action="store_true",
                    help="复用与当前配置匹配的已完成持续画窗口，只补生成剩余窗口")
    ap.add_argument("--fresh", action="store_true",
                    help="重新开始：先清理 windows/segments/frames 等生成过程文件")
    return ap


def _selflift_config(args):
    if not getattr(args, "selflift", False):
        return None
    s1 = int(getattr(args, "selflift_s1", 3))
    s2 = int(getattr(args, "selflift_s2", 2))
    if s1 < 1 or s2 < 1:
        sys.exit("SelfLift 两端步数都必须 ≥ 1")
    scale = normalize_selflift_scale(getattr(args, "selflift_scale", 1.5))
    weight = getattr(args, "selflift_weight", SELFLIFT_WEIGHT) or SELFLIFT_WEIGHT
    if not weight:
        weight = model_settings.load_model_paths().get("h3_latent_upscaler", "")
    if not weight:
        sys.exit("未指定 SelfLift 权重：请在网页右上角「设置」选择，"
                 "或命令行传 --selflift-weight")
    if not os.path.isfile(weight):
        sys.exit(f"SelfLift 权重不存在: {weight}")
    tw, th = selflift_target_size(args.size, scale)
    return {"s1": s1, "s2": s2, "scale": scale,
            "target": f"{tw}x{th}", "weight": weight}


def _load_timeline(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        sys.exit(f"时间线文件无效: {e}")
    markers = []
    for m in data.get("markers") or []:
        markers.append({
            "time": float(m.get("time", 0.0)),
            "image": (m.get("image") or "").strip(),
            "first": bool(m.get("first")),
            "last": bool(m.get("last")),
            "start": bool(m.get("start")),
            "end": bool(m.get("end")),
            "prompt": (m.get("prompt") or "").strip(),
        })
    markers.sort(key=lambda m: m["time"])
    start_idx = first_start_index(markers)
    end_idx = first_end_index(markers)
    if start_idx is not None and end_idx is not None and start_idx >= end_idx:
        sys.exit(f"开始点必须早于结束点：开始为第 {start_idx + 1} 个打点，"
                 f"结束为第 {end_idx + 1} 个打点")
    active_from = start_idx if start_idx is not None else 0
    active_to = end_idx + 1 if end_idx is not None else len(markers)
    for i in range(active_from, active_to):
        m = markers[i]
        if m["image"] and not os.path.isfile(m["image"]):
            sys.exit(f"第 {i + 1} 个打点的参考图不存在: {m['image']}")
    end_image = (data.get("end_image") or "").strip()
    end_last = bool(data.get("end_last"))
    if end_idx is None:
        if end_image and not os.path.isfile(end_image):
            sys.exit(f"结束位置的参考图不存在: {end_image}")
    return {
        "start_first": bool(data.get("start_first")),
        "end_image": end_image,
        "end_last": end_last,
        "markers": markers,
        "start_index": start_idx,
        "end_index": end_idx,
    }


def _prepare_frame(src, dst, sw, sh_, label):
    """把首帧/尾帧参考图按画布比例居中裁切并缩放到目标尺寸。"""
    w, h = ffprobe_wh(src)
    if (w, h) == (sw, sh_):
        shutil.copyfile(src, dst)
        return dst
    r = sh(["ffmpeg", "-y", "-v", "error", "-i", src,
            "-vf", f"scale={sw}:{sh_}:force_original_aspect_ratio=increase:"
                   f"flags=lanczos,crop={sw}:{sh_}", "-frames:v", "1", dst])
    if r.returncode != 0:
        sys.exit(f"{label}预处理失败: {src}")
    return dst


def _timeline_boundaries(args, tl, start_idx, end_idx):
    """构造有效时间线边界，返回 (boundaries, mark_refs)。

    有开始点时，用该打点替代原来的 0s 起点边界；之前的打点不进入边界与参考图。
    开始边界保留该点自己的参考图/首帧/提示词；其“尾帧（左侧段）”不再生效。
    """
    markers = tl["markers"]
    end_upto = end_idx + 1 if end_idx is not None else len(markers)
    if start_idx is not None:
        m0 = markers[start_idx]
        boundaries = [{
            "image": m0["image"] or args.image, "first": m0["first"],
            "last": False, "prep": "", "prompt": m0.get("prompt", ""),
        }]
        for m in markers[start_idx + 1:end_upto]:
            boundaries.append({
                "image": m["image"] or args.image, "first": m["first"],
                "last": m["last"], "prep": "", "prompt": m.get("prompt", ""),
            })
    else:
        boundaries = [{
            "image": args.image, "first": tl["start_first"], "last": False,
            "prep": "", "prompt": "",
        }]
        for m in markers[:end_upto]:
            boundaries.append({
                "image": m["image"] or args.image, "first": m["first"],
                "last": m["last"], "prep": "", "prompt": m.get("prompt", ""),
            })
    if end_idx is None:
        boundaries.append({
            "image": tl["end_image"] or args.image, "first": False,
            "last": tl["end_last"], "prep": "", "prompt": "",
        })
    ref_boundaries = boundaries if start_idx is not None else boundaries[1:]
    mark_refs = [b["image"] for b in ref_boundaries if b["image"]]
    return boundaries, mark_refs


def run_timeline(args, tag, duration):
    t_start = time.time()
    sw, sh_ = (int(x) for x in args.size.lower().split("x"))
    if sw % 32 or sh_ % 32:
        sys.exit(f"非法尺寸 {args.size}：边长必须是 32 的倍数")
    work = ensure_work(tag)
    tl = _load_timeline(args.timeline)
    start_idx = tl["start_index"]
    end_idx = tl["end_index"]
    plan = plan_timeline(duration, [m["time"] for m in tl["markers"]])
    if not plan:
        sys.exit("打点位置无法满足模型的最小间隔/分段网格，请减少打点或调整位置")
    segments, total_frames = effective_segments(plan, end_idx, start_idx)
    if not segments:
        sys.exit("开始/结束范围为空：请确认开始点早于结束点")
    start_frame = (plan["marker_frames"][start_idx]
                   if start_idx is not None else 0)
    print(f"时间线规划：{len(tl['markers'])} 个打点 → {len(segments)} 个有效片段，"
          f"共 {total_frames} 帧 / {total_frames/FPS:.2f} 秒（音频原长 {duration:.2f} 秒）",
          flush=True)
    if start_idx is not None:
        log_info(f"开始点：第 {start_idx + 1} 个打点（{tl['markers'][start_idx]['time']:.2f} 秒），"
                 f"截头偏移 {start_frame} 帧 / {start_frame/FPS:.2f} 秒")
    else:
        log_info("开始点：未设置，从音频 0 秒开始")
    if end_idx is not None:
        log_info(f"结束点：第 {end_idx + 1} 个打点（{tl['markers'][end_idx]['time']:.2f} 秒），"
                 "之后的打点不参与生成")
    else:
        log_info("结束点：未设置，生成到音频末端")
    if getattr(args, "fresh", False) and not args.probe:
        removed = clean_generate_process(work)
        if removed:
            log_info(f"重新开始：已清理生成过程文件 {len(removed)} 项")
        else:
            log_info("重新开始：没有发现可清理的生成过程文件")
    audio_full = prep_audio(args, work, total_frames, start_frame=start_frame)

    # 边界：第一个边界是有效起点，其后是参与的打点/终点
    # 角色约定：first=True 作为该边界“右侧时段”的首帧；
    #           last=True 作为该边界“左侧时段”的尾帧。
    # 因此起点只能 first、终点只能 last，中间边界可以同时 first+last。
    boundaries, _mark_refs = _timeline_boundaries(args, tl, start_idx, end_idx)

    frames_dir = os.path.join(work, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    print("[2/3] 参考图/首尾帧预处理", flush=True)
    for j, b in enumerate(boundaries):
        if (b["first"] or b["last"]) and b["image"]:
            role = ("首帧" if b["first"] else "") + \
                   (("+" if b["first"] and b["last"] else "") +
                    ("尾帧" if b["last"] else ""))
            log_detail(f"边界 {j}：{role}锚点，源 {os.path.basename(b['image'])}，"
                       f"居中裁切并缩放到 {sw}x{sh_}")
            b["prep"] = _prepare_frame(
                b["image"], os.path.join(frames_dir, f"boundary{j}.png"), sw, sh_,
                f"边界 {j} 首/尾帧")
    with open(args.prompt, encoding="utf-8-sig") as fh:
        base_text = fh.read()
    anchors = sum(1 for b in boundaries if b["prep"])
    windows = _timeline_windows(boundaries)
    window_refs = [_window_base_reference(boundaries[a]) for a, _b in windows]
    log_info("参考图：每个持续画窗口只用窗口起点的 1 张参考图作为 <Picture 1>；"
             "未勾选首/尾帧的内部打点不再传参考图")
    for wi, refs in enumerate(window_refs, 1):
        log_info(f"窗口 {wi} 起点参考图：" +
                 " + ".join(os.path.basename(p) for p in refs))
    log_info(f"首/尾帧锚点 {anchors} 个；窗口内未勾选首/尾帧的打点继续用上一段尾帧接续")

    if args.probe:
        seg = segments[0]
        probe_frames = min(124, seg["frames"])
        probe_wav = os.path.join(work, "probe.wav")
        r = sh(["ffmpeg", "-y", "-v", "error", "-i", audio_full,
                "-ss", f"{seg['start']:.6f}", "-t", f"{probe_frames/FPS:.6f}",
                "-c:a", "pcm_s16le", probe_wav])
        if r.returncode != 0:
            sys.exit("试渲音频切片失败")
        first_frame = boundaries[0]["prep"] if boundaries[0]["first"] else ""
        last_frame = ""
        if probe_frames == seg["frames"] and boundaries[1]["last"]:
            last_frame = boundaries[1]["prep"]
        probe_refs = window_refs[0]
        probe_out = os.path.join(OUT, f"{tag}_probe.mp4")
        print(f"[3/3] 试渲首窗：{probe_frames} 帧 / {probe_frames/FPS:.2f} 秒 @ {args.size}",
              flush=True)
        log_info(f"试渲范围：有效第 1 段从 {seg['start']:.2f} 秒起；只用于确认构图/口型")
        probe_prompt = os.path.join(work, "probe_prompt.txt")
        with open(probe_prompt, "w", encoding="utf-8") as fh:
            fh.write(base_text)
        cmd = _render_cmd(args, probe_refs[0], probe_wav, probe_out, probe_frames,
                          first_frame, last_frame, prompt=probe_prompt)
        r = sh(cmd)
        if r.returncode != 0 or not os.path.exists(probe_out):
            sys.exit("试渲失败（检查上游 stderr）")
        meta = load_meta(tag)
        arts = dict(meta.get("artifacts") or {})
        arts["probe"] = probe_out
        update_meta(tag, artifacts=arts,
                    inputs={"image": args.image, "audio": args.audio,
                            "prompt": args.prompt},
                    renders={"probe": _render_entry(args, segments, probe_frames,
                                                    probe=True)},
                    timeline={
                        "markers": tl["markers"], "start_first": tl["start_first"],
                        "end_image": tl["end_image"], "end_last": tl["end_last"],
                        "effective_start_index": start_idx,
                        "effective_start_frame": start_frame,
                        "effective_end_index": end_idx,
                        "effective_segments": segments,
                    })
        log_info(f"试渲完成，总耗时 {fmt_duration(time.time() - t_start)}")
        print(f"\n[probe] 试渲完成 -> {probe_out}", flush=True)
        print("确认构图/服装/口型后，运行生成模块全片即可。", flush=True)
        return probe_out

    segdir = os.path.join(work, "segments")
    windir = os.path.join(work, "windows")
    os.makedirs(segdir, exist_ok=True)
    os.makedirs(windir, exist_ok=True)
    fwd = lambda p: os.path.normpath(p).replace("\\", "/")  # noqa: E731
    wavs = [os.path.join(segdir, f"seg{i + 1}.wav") for i in range(len(segments))]
    shots_by_window = []
    for wi, ((a, b), refs) in enumerate(zip(windows, window_refs)):
        visual_specs = [fwd(p) + ":match" for p in refs]
        shots = _window_shots(args, boundaries, segments, a, b, visual_specs,
                              wavs, base_text)
        shots_by_window.append(shots)
        missing = sorted({n for shot in shots
                          for n in _picture_refs_out_of_range(shot["prompt"], len(refs))})
        if missing:
            log_info(f"窗口 {wi + 1} 只有 {len(refs)} 张参考图，但提示词仍引用 "
                     + "、".join(f"<Picture {n}>" for n in missing)
                     + "；请改用本窗口的 <Picture 1>（窗口起点参考图）。")
    global_meta = _resume_global(args, boundaries, tag)
    window_keys = [_window_key(global_meta, shots) for shots in shots_by_window]
    resume_wanted = (bool(getattr(args, "resume", False))
                     and not getattr(args, "fresh", False))
    old_manifest = _read_resume_manifest(windir) if resume_wanted else None
    old_by_index = {}
    if old_manifest:
        for w in old_manifest.get("windows", []):
            try:
                old_by_index[int(w.get("index"))] = w
            except (TypeError, ValueError, AttributeError):
                continue
    reuse = []
    window_output_paths = []
    legacy_flags = []
    for wi, (a, b) in enumerate(windows):
        idx = wi + 1
        out_win = os.path.join(windir, f"window{idx}.mp4")
        reusing = False
        legacy = False
        if resume_wanted:
            old = old_by_index.get(idx)
            if (old and old.get("key") == window_keys[wi]
                    and old.get("done") is True and old.get("output")
                    and os.path.isfile(str(old.get("output")))
                    and os.path.getsize(str(old.get("output"))) > 0
                    and _storyboard_matches(
                        os.path.join(windir, f"window{idx}.json"),
                        shots_by_window[wi])):
                out_win = str(old["output"])
                reusing = True
            if not reusing and old_manifest is None and b - a == 1:
                part = os.path.join(segdir, f"part{a + 1}.mp4")
                if (os.path.isfile(part) and os.path.getsize(part) > 0
                        and _legacy_part_matches(part, args,
                                                 shots_by_window[wi][0])):
                    out_win = part
                    reusing = True
                    legacy = True
        reuse.append(reusing)
        window_output_paths.append(out_win)
        legacy_flags.append(legacy)

    if resume_wanted:
        reused_count = sum(1 for x in reuse if x)
        if reused_count:
            log_info(f"续跑：复用 {reused_count}/{len(windows)} 个已完成窗口；"
                     f"还需渲染 {len(windows) - reused_count} 个窗口")
            if any(legacy_flags):
                log_info(f"其中 {sum(1 for x in legacy_flags if x)} 个复用旧版 "
                         f"segments/part*.mp4，已通过内嵌元数据校验")
        else:
            log_info("续跑：没有找到与当前配置匹配的已完成窗口，将从第 1 个窗口重新生成")
    mode = "SelfLift" if getattr(args, "_selflift", None) else "窗口化"
    print(f"[3/3] 持续画窗口渲染（{mode}）：{len(windows)} 个窗口 / {len(segments)} 段，"
          f"共 {total_frames} 帧 / {total_frames/FPS:.2f} 秒", flush=True)
    log_info(f"按首尾帧拆为 {len(windows)} 个持续画窗口；"
             f"未勾选首尾帧的打点在窗口内以上一段尾帧接续")
    for wi, shots in enumerate(shots_by_window, 1):
        _write_json_atomic(os.path.join(windir, f"window{wi}.json"),
                           {"shots": shots})
    manifest_windows = []
    for wi, (a, b) in enumerate(windows, 1):
        wframes = sum(segments[k]["frames"] for k in range(a, b))
        entry = {
            "index": wi, "start_segment": a + 1, "end_segment": b,
            "segments": b - a, "shots": len(shots_by_window[wi - 1]),
            "frames": wframes,
            "start_first": bool(boundaries[a].get("first") and boundaries[a].get("prep")),
            "end_last": bool(boundaries[b].get("last") and boundaries[b].get("prep")),
            "chained_markers": b - a - 1,
            "output": window_output_paths[wi - 1],
            "storyboard": os.path.join(windir, f"window{wi}.json"),
            "reused": bool(reuse[wi - 1]),
            "legacy": bool(legacy_flags[wi - 1]),
            "done": bool(reuse[wi - 1]),
        }
        manifest_windows.append({**entry, "key": window_keys[wi - 1]})
    manifest_path = os.path.join(windir, RESUME_MANIFEST)
    manifest_doc = {
        "format": RESUME_FORMAT, "tag": tag,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "global": global_meta, "windows": manifest_windows,
    }
    _write_json_atomic(manifest_path, manifest_doc)
    window_meta = manifest_windows

    window_outputs = []
    total_t0 = time.time()
    for wi, (a, b) in enumerate(windows, 1):
        wframes = sum(segments[k]["frames"] for k in range(a, b))
        start_first = bool(boundaries[a].get("first") and boundaries[a].get("prep"))
        end_last = bool(boundaries[b].get("last") and boundaries[b].get("prep"))
        print(f"  窗口 {wi}/{len(windows)}：段 {a + 1}–{b}（{b - a} 段，{wframes} 帧 / "
              f"{wframes/FPS:.2f} 秒）· 首帧 {'锚点' if start_first else '无'} · "
              f"尾帧 {'锚点' if end_last else '无'}"
              + (" · 已完成，复用" if reuse[wi - 1] else ""), flush=True)
        log_info(f"持续画窗口 {wi}/{len(windows)}：段 {a + 1}–{b}；"
                 f"窗口内未勾选首尾帧的打点 {b - a - 1} 个，窗口内衔接生成")
        if reuse[wi - 1]:
            kind = "旧版分段" if legacy_flags[wi - 1] else "已完成窗口"
            log_info(f"复用{kind}（跳过渲染）：{window_output_paths[wi - 1]}")
            window_outputs.append(window_output_paths[wi - 1])
            continue
        for i in range(a, b):
            seg = segments[i]
            wav = wavs[i]
            r = sh(["ffmpeg", "-y", "-v", "error", "-i", audio_full,
                    "-ss", f"{seg['start']:.6f}", "-t", f"{seg['duration']:.6f}",
                    "-c:a", "pcm_s16le", wav])
            if r.returncode != 0:
                sys.exit(f"第 {i + 1} 段音频切片失败")
            seg_prompt = (boundaries[i].get("prompt") or "").strip()
            if seg_prompt:
                with open(os.path.join(segdir, f"prompt{i + 1}.txt"),
                          "w", encoding="utf-8") as fh:
                    fh.write(seg_prompt)
        for i in range(a, b):
            seg = segments[i]
            frames = seg["frames"]
            seg_prompt = (boundaries[i].get("prompt") or "").strip()
            first_label = ("锚点" if start_first else "无") if i == a else "接续上一段"
            last_label = ("锚点" if end_last else "无") if i == b - 1 else "—"
            print(f"    shot {i - a + 1}/{b - a}（段 {i + 1}）：{frames} 帧（{frames/FPS:.2f}s）"
                  f" · 首帧 {first_label} · 尾帧 {last_label}", flush=True)
            log_detail(f"时间范围 {seg['start']:.2f}–{seg['start'] + seg['duration']:.2f} 秒；"
                       f"提示词{'使用该打点覆盖' if seg_prompt else '沿用基础提示词'}")
        storyboard = os.path.join(windir, f"window{wi}.json")
        out_win = window_output_paths[wi - 1]
        cmd = _shots_cmd(args, storyboard, out_win)
        r = sh(cmd)
        if r.returncode != 0 or not os.path.exists(out_win):
            sys.exit(f"第 {wi} 个持续画窗口渲染失败（检查上游 stderr）")
        window_outputs.append(out_win)
        manifest_doc["windows"][wi - 1]["done"] = True
        _write_json_atomic(manifest_path, manifest_doc)
        log_info(f"进度：第 {wi}/{len(windows)} 个持续画窗口完成；"
                 f"累计耗时 {fmt_duration(time.time() - total_t0)}")
    log_info(f"全部 {len(windows)} 个持续画窗口已完成，"
             f"累计耗时 {fmt_duration(time.time() - total_t0)}")

    master = args.out or os.path.join(work, "master.mp4")
    multi_shot = any(b - a > 1 for a, b in windows)
    if len(window_outputs) == 1 and not multi_shot:
        log_info(f"只有 1 个窗口 1 段，复制窗口作为母版：{master}")
        if os.path.exists(master):
            os.remove(master)
        # 保留 windows/window1.mp4：resume.json 的 output 指向它；若 move 走，续跑会找不到 output
        # 而误判为不匹配并重新渲染（单窗任务原本也有这个坑）。
        shutil.copy2(window_outputs[0], master)
    else:
        concat_list = os.path.join(windir, "concat.txt")
        with open(concat_list, "w", encoding="utf-8") as fh:
            for p in window_outputs:
                fh.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
        log_info(f"正在合并 {len(window_outputs)} 个窗口的视频与完整音轨：{master}")
        if os.path.exists(master):
            os.remove(master)
        r = sh(["ffmpeg", "-y", "-v", "warning", "-f", "concat", "-safe", "0",
                "-i", concat_list, "-i", audio_full,
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", master])
        if r.returncode != 0:
            sys.exit("持续画窗口合并失败")
        log_info(f"母版合并完成：{master}")
    if not os.path.exists(master):
        sys.exit("合并后的母版不存在")

    update_meta(tag,
                artifacts={"master": master, "qc_video": None, "final": None},
                qc=None, final_qc=None, delivery=None,
                inputs={"image": args.image, "audio": args.audio,
                        "prompt": args.prompt},
                size=args.size, seed=args.seed, frames=total_frames,
                renders={"master": _render_entry(args, segments, total_frames)},
                timeline={"markers": tl["markers"],
                          "start_first": tl["start_first"],
                          "end_image": tl["end_image"],
                          "end_last": tl["end_last"],
                          "effective_start_index": start_idx,
                          "effective_start_frame": start_frame,
                          "effective_end_index": end_idx,
                          "effective_segments": segments,
                          "persistent_windows": window_meta,
                          "plan": plan})
    log_info(f"生成完成，总耗时 {fmt_duration(time.time() - t_start)}；母版：{master}")
    print(f"\n=== 产物: {master} ===", flush=True)
    return master


def run(args):
    if getattr(args, "resume", False) and getattr(args, "fresh", False):
        sys.exit("--resume 与 --fresh 只能选一个")
    if args.probe and (getattr(args, "resume", False) or getattr(args, "fresh", False)):
        log_info("试渲不使用续跑/清理选项")
    for p in (args.image, args.audio, args.prompt):
        if not os.path.exists(p):
            sys.exit(f"文件不存在: {p}")
    if args.first_frame and not os.path.exists(args.first_frame):
        sys.exit(f"首帧不存在: {args.first_frame}")

    t_all = time.time()
    tag = normalize_tag(args.tag or os.path.splitext(os.path.basename(args.audio))[0])
    work = ensure_work(tag)
    d = ffprobe_duration(args.audio)
    print(f"\n=== ① 生成模块开始｜tag={tag}｜{time.strftime('%H:%M:%S')} ===", flush=True)
    log_info(f"输入检查通过：参考图 {args.image}")
    if args.first_frame:
        log_info(f"首帧图：{args.first_frame}")
    log_info(f"音频：{args.audio}（{d:.2f} 秒）")
    log_info(f"提示词：{args.prompt}")
    log_info(f"目标尺寸：{args.size}；种子：{args.seed}")
    log_info(f"运行模式：{'试渲首窗' if args.probe else '全片'} + "
             f"{'时间线持续画窗口' if args.timeline else '传统单段'}")
    log_info(f"工作目录：{work}")
    main_q = render_mod.resolved_main_quant(args)
    language_q_req = render_mod.resolved_language_quant(args)
    if render_mod.h3_text_encoder_path(args):
        text_q = render_mod.text_quant(args)
    else:
        text_q = render_mod.text_quant_for(_MODELS, language_q_req)
    log_info(f"生成档位：主模型 {render_mod.main_quant_label(main_q)}/"
             f"{render_mod.DIT_QUANTS[main_q]}；"
             f"语言模型 {language_q_req.upper()}/{text_q}；"
             f"Spark {render_mod.normalize_spark(getattr(args, 'spark', 'on'))}")
    slf = _selflift_config(args)
    setattr(args, "_selflift", slf)
    if slf:
        log_info(f"SelfLift 已启用：{slf['s1']}+{slf['s2']} 步，"
                 f"倍率 {slf['scale']:.1f}x → {slf['target']}（不启用窗口）")
    else:
        log_info(f"渲染方式：窗口化（每窗 {WINDOW_FRAMES} 帧，重叠 {WINDOW_OVERLAP} 帧）")
    if args.timeline:
        return run_timeline(args, tag, d)

    # ---------------- 传统单段模式（保持原有行为） ----------------
    frames = grid_frames(d)
    log_info(f"音频 {d:.2f} 秒 → 按 17k+5 网格取 {frames} 帧（{frames/FPS:.2f} 秒）")
    audio_full = prep_audio(args, work, frames)
    ref = prep_image(args, work)

    if args.probe:
        probe_frames = min(124, frames)
        probe_out = os.path.join(OUT, f"{tag}_probe.mp4")
        log_info(f"试渲：只渲染前 {probe_frames} 帧（{probe_frames/FPS:.2f} 秒）用于确认")
        render(args, ref, audio_full, probe_out, probe_frames)
        meta = load_meta(tag)
        arts = dict(meta.get("artifacts") or {})
        arts["probe"] = probe_out
        update_meta(tag, artifacts=arts, inputs={
            "image": args.image, "audio": args.audio,
            "prompt": args.prompt,
            "first_frame": args.first_frame,
        }, renders={"probe": _render_entry(args, [], probe_frames, probe=True)})
        log_info(f"试渲完成，总耗时 {fmt_duration(time.time() - t_all)}")
        print(f"\n[probe] 试渲完成 -> {probe_out}", flush=True)
        print("确认构图/服装/口型后，运行生成模块全片即可（会重新渲染，不跳过）。", flush=True)
        return probe_out

    master = args.out or os.path.join(work, "master.mp4")
    render(args, ref, audio_full, master, frames)
    update_meta(tag, artifacts={"master": master, "qc_video": None, "final": None},
                qc=None, final_qc=None, delivery=None,
                inputs={"image": args.image, "audio": args.audio,
                        "prompt": args.prompt,
                        "first_frame": args.first_frame},
                size=args.size, seed=args.seed, frames=frames,
                renders={"master": _render_entry(
                    args, [{"start_frame": 0, "frames": frames}], frames)})
    log_info(f"生成完成，总耗时 {fmt_duration(time.time() - t_all)}；母版：{master}")
    print(f"\n=== 产物: {master} ===", flush=True)
    return master


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
