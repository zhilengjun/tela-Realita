#!/usr/bin/env python3
"""单段渲染：把"一张图 + 一段音频"渲染成一段 mp4，并可导出尾帧给下一段续接。

封装的是 Tela 0.5.23 的渲染命令；固定加 --preview off，避免终端运行时触发实时预览或自动下载预览权重。

也支持 --shots-file：把一份 tela storyboard JSON 交给 `tela render --shots`，在同一个
持久引擎里连续渲染多个 shot，按 shot 的 first_frame / chain 接续。

用法:
    python render.py --image ref.png --audio seg1.wav --seconds 5.17 -o out/part1.mp4
    python render.py --image ref.png --audio seg2.wav --frames 124 \\
                     --first-frame out/part1.last.png -o out/part2.mp4

    --seconds 5.17   按时间给，脚本自动换算成合法帧数（17k+5 网格）
    --frames 124     直接指定帧数，优先于 --seconds
    --save-last      渲染后导出尾帧 <out>.last.png，用于下一段 --first-frame
    --dry-run        只打印命令不执行
"""
import argparse
import json
import os
import subprocess
import sys
import time

from film_common import fmt_duration, run_with_heartbeat
import model_settings

FPS = 24
TELA = "tela"
MODELS = (os.environ.get("COMFYUI_MODELS")
          or os.environ.get("TELA_MODELS") or "")
# 旧命令行兼容用精度名；模型文件本身全部来自工作台设置或显式路径参数。
DEFAULT_MAIN_QUANT = "int4-w4a4"
DIT_QUANTS = {"int4-w4a4": "w4a4", "int4-w4a8": "w4a8", "int8": "int8"}
MAIN_QUANT_LABELS = {"int4-w4a4": "INT4-w4a4", "int4-w4a8": "INT4-w4a8", "int8": "INT8"}
# 旧配置/旧脚本里的 int4 就是原来的 INT4（W4A4 激活）；新值统一用带激活档的写法。
MAIN_QUANT_ALIASES = {"int4": "int4-w4a4", "w4a4": "int4-w4a4", "int4_w4a4": "int4-w4a4",
                      "w4a8": "int4-w4a8", "int4_w4a8": "int4-w4a8"}
TEXT_QUANTS = {"int4": "w4a8", "int8": "int8"}


def normalize_main_quant(value):
    """主模型精度档：int4-w4a4 / int4-w4a8 / int8；旧值 int4 兼容为 int4-w4a4。"""
    raw = str(value or "").strip().lower()
    raw = MAIN_QUANT_ALIASES.get(raw, raw)
    return raw if raw in DIT_QUANTS else DEFAULT_MAIN_QUANT


def main_quant_label(value):
    return MAIN_QUANT_LABELS[normalize_main_quant(value)]


def normalize_language_quant(value):
    return "int8" if str(value or "").strip().lower() == "int8" else "int4"


def normalize_spark(value):
    return "off" if str(value if value is not None else "on").strip().lower() in (
        "off", "0", "false", "no") else "on"


def text_quant_for(models, language_quant="int4"):
    """旧语言模型精度名 → Tela 的 --quant text 档位（4-bit 按 Tela 约定为 W4A8）。"""
    return TEXT_QUANTS[normalize_language_quant(language_quant)]


def text_quant(args):
    path = h3_text_encoder_path(args)
    if path:
        return model_settings.text_quant_for_path(path)
    models = getattr(args, "models", MODELS) or _derive_models_root(args)
    return text_quant_for(models,
                         getattr(args, "language_quant", "int4"))


def _path_arg(args, name):
    return str(getattr(args, name, "") or "").strip().replace("\\", "/")


def _saved_model_path(key):
    return str(model_settings.load_model_paths().get(key, "") or "").strip().replace("\\", "/")


def h3_model_path(args):
    return _path_arg(args, "h3_model") or _saved_model_path("h3_checkpoint")


def h3_text_encoder_path(args):
    return _path_arg(args, "h3_text_encoder") or _saved_model_path("h3_text_encoder")


def h3_video_vae_path(args):
    return _path_arg(args, "h3_video_vae") or _saved_model_path("h3_video_vae")


def h3_audio_vae_path(args):
    return _path_arg(args, "h3_audio_vae") or _saved_model_path("h3_audio_vae")


def resolved_main_quant(args):
    """主模型精度：设置里明确选了主模型文件时按文件名派生（INT4 → W4A4）。"""
    path = h3_model_path(args)
    if path:
        return model_settings.main_quant_for_path(path)
    return normalize_main_quant(getattr(args, "model_quant", DEFAULT_MAIN_QUANT))


def resolved_language_quant(args):
    path = h3_text_encoder_path(args)
    if path:
        return model_settings.language_quant_for_path(path)
    return normalize_language_quant(getattr(args, "language_quant", "int4"))


def _forward_path(path):
    return os.path.normpath(str(path or "")).replace("\\", "/")


def _derive_models_root(args):
    """没有显式模型根目录时，从显式选中的模型路径反推出 ComfyUI models 根。"""
    for getter, folder in ((h3_model_path, "diffusion_models"),
                           (h3_text_encoder_path, "text_encoders"),
                           (h3_video_vae_path, "vae"),
                           (h3_audio_vae_path, "vae")):
        p = _forward_path(getter(args))
        if not p:
            continue
        parts = p.rsplit("/", 2)
        if len(parts) == 3 and parts[1].lower() == folder:
            return parts[0].rstrip("/") or (parts[0] if parts[0] else "/")
    return ""


def _path_under_models(path, models):
    p = _forward_path(path)
    m = _forward_path(models).rstrip("/")
    return p.lower().startswith(m.lower() + "/")


def _profile_path(path, models):
    p = _forward_path(path)
    if not p:
        return ""
    m = _forward_path(models).rstrip("/")
    if os.path.isabs(p) and p.lower().startswith(m.lower() + "/"):
        return p[len(m) + 1:]
    return p


def _is_default_model_path(path, models, filename):
    p = _forward_path(path)
    if not p:
        return True
    return (os.path.basename(p).lower() == filename.lower()
            and _path_under_models(p, models))


def profile_for(args, models):
    """写入续跑全局 key 的生成器配置指纹。"""
    models = models or _derive_models_root(args)
    main_q = resolved_main_quant(args)
    text_q = (text_quant(args) if h3_text_encoder_path(args)
              else text_quant_for(models, getattr(args, "language_quant", "int4")))
    prof = {"checkpoint": _profile_path(_model_path(args), models),
            "dit_quant": DIT_QUANTS[main_q],
            "text_quant": text_q,
            "spark": normalize_spark(getattr(args, "spark", "on"))}
    # 旧版自动搜索路径只由精度决定；换成别的编码器/VAE 文件时追加路径，
    # 让续跑指纹能区分同精度但不同文件的组合，同时保持旧清单可复用。
    te = h3_text_encoder_path(args)
    legacy_te = ("qwen3vl_32b_minimax_h3_int4.safetensors" if text_q == "w4a8"
                 else "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    if te and not _is_default_model_path(te, models, legacy_te):
        prof["text_encoder"] = _profile_path(te, models)
    vv = h3_video_vae_path(args)
    if vv and not _is_default_model_path(
            vv, models, "minimax_h3_video_vae_int8_convrot.safetensors"):
        prof["video_vae"] = _profile_path(vv, models)
    av = h3_audio_vae_path(args)
    if av and not _is_default_model_path(
            av, models, "minimax_h3_audio_vae_fp32.safetensors"):
        prof["audio_vae"] = _profile_path(av, models)
    return prof


def profile_for_models(models):
    """当前保存的模型路径设置下的生成器配置指纹（旧调用/验证脚本用）。"""
    saved = model_settings.load_model_paths()
    args = argparse.Namespace(
        h3_model=saved.get("h3_checkpoint", ""),
        h3_text_encoder=saved.get("h3_text_encoder", ""),
        h3_video_vae=saved.get("h3_video_vae", ""),
        h3_audio_vae=saved.get("h3_audio_vae", ""),
        spark="on", models=models)
    return profile_for(args, models)


def render_profile(args):
    return profile_for(args, getattr(args, "models", MODELS))


def _quant_args(args):
    main_q = resolved_main_quant(args)
    parts = ["--quant", f"dit={DIT_QUANTS[main_q]}",
             "--quant", f"text={text_quant(args)}"]
    video_vae = h3_video_vae_path(args)
    if video_vae:
        parts += ["--quant", "vae-video-dec="
                  + model_settings.video_vae_quant_for_path(video_vae)]
    return parts


def _model_file(args):
    return h3_model_path(args)


def _model_path(args):
    return _model_file(args)


def _checkpoint_arg(args):
    path = _model_file(args)
    if not path:
        raise ValueError("未指定 H3 主模型：请先在模型路径设置中选择")
    return _forward_path(path)


def model_path_args(args):
    """显式传给 Tela 的文本编码器 / VAE 路径参数（设置界面提供的值）。"""
    out = []
    text_encoder = h3_text_encoder_path(args)
    if text_encoder:
        out += ["--text-encoder", text_encoder]
    video_vae = h3_video_vae_path(args)
    if video_vae:
        # 同一个文件同时承担 VAE 编码（参考图/关键帧）和解码（输出视频）；
        # Tela 0.5.23 用两个隐藏参数分别指定，必须都显式传入，避免回退到自动搜索。
        out += ["--video-vae", video_vae,
                "--video-vae-decode", video_vae]
    audio_vae = h3_audio_vae_path(args)
    if audio_vae:
        out += ["--audio-vae", audio_vae]
    return out


def _spark_args(args):
    """mod_generate 把 Spark 放进 --extra（保持旧续跑 key）；只有显式没带时才补。"""
    extra = (getattr(args, "extra", "") or "").split()
    if any(t == "--spark" or t.startswith("--spark=") for t in extra):
        return []
    return ["--spark", normalize_spark(getattr(args, "spark", "on"))]


def grid_frames(seconds, fps=FPS):
    """该模型只接受 17k+5 帧：5/22/39/56/73/90/107/124/141/158/175/192/209/226/243/260/
    .../362(15.1s)/.../651(27.1s)。非法值会被 tela 向上吸附（248 -> 260），帧数一变
    整条片子就重画，所以这里主动算准。默认向下取整（不超过请求时长）。"""
    avail = int(seconds * fps + 0.5)
    k = max((avail - 5) // 17, 0)
    return 17 * k + 5


def grid_frames_nearest(seconds, fps=FPS):
    """取最接近请求时长的合法帧数。均分多段时用它，否则每段都会被向下取整
    （5.0 s -> 107 帧 = 4.46 s，12 段累计丢 6.5 s 音频）。"""
    avail = seconds * fps
    k = max(round((avail - 5) / 17), 0)
    return 17 * k + 5


def build(args):
    frames = args.frames or grid_frames(args.seconds or 5.0)
    fwd = lambda p: os.path.normpath(p).replace("\\", "/")  # noqa: E731
    # --audio 既可以是路径，也可以是模式词（Ref2VA 用 generate，纯画面用 none）
    audio = args.audio if args.audio in ("generate", "none", "forced") else fwd(args.audio)
    cmd = [args.tela, "render",
           "--checkpoint", _checkpoint_arg(args),
           *_quant_args(args), *model_path_args(args),
           *_spark_args(args), "--lora", "none",
           "--size", args.size,
           "--sampler", "lcm", "--steps", str(args.steps),
           "--shift", args.shift,
           "--seed", str(args.seed),
           "--vram-budget", args.vram,
           "--preview", "off",
           "--prompt", "@" + fwd(args.prompt),
           "--audio", audio,
           "--frames", str(frames)]
    if args.pins:
        # --pins 的每个索引都要配一张 --ref，同一个文件重复传即可
        idx = [s.strip() for s in args.pins.split(",") if s.strip()]
        for _ in idx:
            cmd += ["--ref", f"{fwd(args.image)}:match"]
        cmd += ["--pins", ",".join(idx)]
        if args.keyframe_until:
            cmd += ["--keyframe-until", str(args.keyframe_until)]
    else:
        cmd += ["--ref", f"{fwd(args.image)}:match"]
    # RefA2VA 的音色参考：--ref <wav> 会变成 <Audio 1>
    for a in args.ref_audio:
        cmd += ["--ref", fwd(a)]
    if args.first_frame:
        cmd += ["--first-frame", fwd(args.first_frame)]
    if args.last_frame:
        cmd += ["--last-frame", fwd(args.last_frame)]
    if args.latent_upscaler:
        cmd += ["--latent-upscaler", args.latent_upscaler]
    if args.extra:
        cmd += args.extra.split()
    cmd += ["-o", args.out]
    return cmd, frames


def build_shots(args):
    """一个持续画窗口 = 一次 tela --shots 调用；每 shot 的提示词/音频/首尾帧在 JSON 里。"""
    fwd = lambda p: os.path.normpath(p).replace("\\", "/")  # noqa: E731
    cmd = [args.tela, "render",
           "--checkpoint", _checkpoint_arg(args),
           *_quant_args(args), *model_path_args(args),
           *_spark_args(args), "--lora", "none",
           "--size", args.size,
           "--sampler", "lcm", "--steps", str(args.steps),
           "--shift", args.shift,
           "--seed", str(args.seed),
           "--vram-budget", args.vram,
           "--preview", "off",
           "--shots", "@" + fwd(args.shots_file),
           "--audio", "forced"]
    if args.latent_upscaler:
        cmd += ["--latent-upscaler", args.latent_upscaler]
    if args.extra:
        cmd += args.extra.split()
    cmd += ["-o", args.out]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="", help="参考图，决定构图与人物（shots 模式可省）")
    ap.add_argument("--audio", default="",
                    help="该段音频路径；或 generate（Ref2VA，模型自己生成语音）/ none / forced")
    ap.add_argument("--shots-file", default="",
                    help="tela storyboard JSON 路径；设置后走多 shot 持续画窗口渲染")
    ap.add_argument("--ref-audio", action="append", default=[],
                    help="音色参考音频（RefA2VA），会成为 <Audio 1>，可重复")
    ap.add_argument("-o", "--out", required=True)
    default_prompt = os.path.normpath(os.path.join(os.path.dirname(__file__),
                                                   "..", "prompts", "prompt_refa2v_tight.txt"))
    ap.add_argument("--prompt", default=default_prompt)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--size", default="544x960")
    ap.add_argument("--model-quant", type=normalize_main_quant,
                    choices=tuple(DIT_QUANTS), default=DEFAULT_MAIN_QUANT,
                    help="主模型精度：int4-w4a4 / int4-w4a8 共用同一份 INT4 权重，"
                         "仅运行时激活量化不同；int8 使用 INT8；旧值 int4 等同 int4-w4a4")
    ap.add_argument("--language-quant", "--voice-quant", dest="language_quant",
                    choices=("int4", "int8"), default="int4",
                    help="语言模型(Qwen3VL 文本编码器)精度：int4 使用 W4A8 预量化文件（旧名 --voice-quant 兼容）")
    ap.add_argument("--h3-model", default="",
                    help="H3 主模型完整路径（工作台模型路径设置提供；给出时按文件派生精度）")
    ap.add_argument("--h3-text-encoder", default="",
                    help="H3 文本/参考编码器完整路径（设置界面提供）")
    ap.add_argument("--h3-video-vae", default="",
                    help="H3 视频 VAE 完整路径（设置界面提供）")
    ap.add_argument("--h3-audio-vae", default="",
                    help="H3 音频 VAE 完整路径（设置界面提供）")
    ap.add_argument("--spark", choices=("on", "off"), default="on",
                    help="Spark 稀疏注意力（默认开启）")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--shift", default="12/3", help="官方推荐 5/3，实测 12/3 更接近 6 步的锐度")
    ap.add_argument("--vram", default="12gb")
    ap.add_argument("--first-frame", default="")
    ap.add_argument("--last-frame", default="",
                    help="尾帧图（作为输出的最后一帧锚点）")
    ap.add_argument("--latent-upscaler", default="",
                    help="SelfLift：<权重完整路径>:S1+S2:size=WxH；需配合 --steps S1+S2")
    ap.add_argument("--pins", default="",
                    help="多点锚定帧索引，如 0,52,104,156,208,259（每个索引自动配一张同样的 --ref）")
    ap.add_argument("--keyframe-until", type=float, default=0.0,
                    help="锚点释放阈值；4 步蒸馏上实测无效，保留仅作实验")
    ap.add_argument("--save-last", action="store_true")
    ap.add_argument("--extra", default="", help="额外的 tela 参数，原样追加")
    ap.add_argument("--tela", default=TELA)
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not h3_model_path(args):
        ap.error("未指定 H3 主模型：请在网页右上角「设置」选择模型，"
                 "或命令行传 --h3-model")
    main_q = resolved_main_quant(args)
    language_q = resolved_language_quant(args)
    text_q = text_quant(args)
    print(f"  生成精度：主模型 {main_quant_label(main_q)}/{DIT_QUANTS[main_q]} · "
          f"语言模型 {language_q}/{text_q} · Spark {normalize_spark(args.spark)}",
          file=sys.stderr, flush=True)
    shot_count = 0
    if args.shots_file:
        if not os.path.isfile(args.shots_file):
            ap.error(f"shots 文件不存在: {args.shots_file}")
        with open(args.shots_file, encoding="utf-8") as fh:
            doc = json.load(fh)
        shots = doc.get("shots", []) if isinstance(doc, dict) else doc
        if not isinstance(shots, list) or not shots:
            ap.error("shots 文件必须是非空的 shot 数组")
        shot_count = len(shots)
        frames = sum(int(s.get("frames") or 0) for s in shots if isinstance(s, dict))
        if frames <= 0:
            ap.error("shots 中必须为每个 shot 指定 frames")
        cmd = build_shots(args)
    else:
        if not args.image:
            ap.error("--image 必填（非 shots 模式）")
        if not args.audio:
            ap.error("--audio 必填（非 shots 模式）")
        cmd, frames = build(args)
    dur = frames / FPS
    if shot_count:
        print(f"  tela 开始渲染持续画窗口：{shot_count} 个 shot / {frames} 帧 / {dur:.2f} 秒 "
              f"@ {args.size}，种子 {args.seed}，输出 {args.out}",
              file=sys.stderr, flush=True)
    else:
        print(f"  tela 开始渲染：{frames} 帧 / {dur:.2f} 秒 @ {args.size}，"
              f"种子 {args.seed}，输出 {args.out}", file=sys.stderr, flush=True)
    if args.dry_run:
        print("tela 命令：" + " ".join(f'"{c}"' if " " in c else c for c in cmd),
              file=sys.stderr, flush=True)
        return

    env = dict(os.environ)
    if args.models:
        env["COMFYUI_MODELS"] = args.models
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    label = (f"tela 持续画窗口（{shot_count} shot / {frames} 帧）" if shot_count
             else f"tela 渲染（{frames} 帧）")
    rc = run_with_heartbeat(cmd, label=label, env=env)
    if rc != 0:
        sys.exit(f"tela 失败，退出码 {rc}")
    print(f"  tela 渲染返回成功，用时 {fmt_duration(time.time() - t0)}",
          file=sys.stderr, flush=True)

    if args.save_last:
        last = os.path.splitext(args.out)[0] + ".last.png"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.out,
                        "-vf", f"select='eq(n\\,{frames - 1})'", "-vframes", "1", last],
                       check=True)
        print(f"  已保存尾帧：{last}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
