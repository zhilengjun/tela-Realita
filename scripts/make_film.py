#!/usr/bin/env python3
"""一键出片 CLI（兼容入口）：依次调用三个独立模块。

生产链已拆成三个可单独运行的模块，网页工作台分别调用它们：
  1. mod_generate.py   生成：音频吸附 + 参考图预处理 + 持续画窗口渲染 -> 无损母版
  2. mod_qc_repair.py  画面质检修复：质检 + 自动修复（按需）
  3. mod_scale_crop.py 缩放裁剪：Lanczos 缩放 + 居中裁切 + 交付编码

本脚本保留原来的“一条命令走完”用法，方便命令行一次跑全流程；
网页端按模块单独选择运行，中间产物通过 out/film_<tag>_work/meta.json 衔接。

固定路线（全部经过 2026-12-14 实测验证，不要现场重新推导）：
  音频吸附 17k+5 网格；默认参考图原图直传（仅 --first-frame 时才缩放）；
  时间线按首尾帧拆持续画窗口，窗口内 tela --shots 接续（窗口化 124 帧/窗、overlap 22、warmup:2:5，crf0 yuv444p 无损母版）；
  多项质检 + 漂移归正 + Lanczos 交付 1080x1920 / 1920x1080。

用法：
  python scripts/make_film.py --image refs/x.png --audio song.wav --prompt prompts/p.txt
  可选：--first-frame 首帧.png、--size 544x960（默认）、--seed N、
        --model-quant int4-w4a4|int4-w4a8|int8（默认 int4-w4a4；两个 INT4 档共用
        同一份权重，仅运行时激活量化不同）、--language-quant int4|int8（默认 int4）、
        --spark on|off（默认 on）、--probe（只渲首窗 124 帧供人工确认）、--tag 名字、--out 输出路径
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# 子进程 stdout 默认跟随控制台代码页（未 chcp 65001 时是 GBK），
# 父进程 film_server 按 UTF-8 读，中文打印会乱码导致完成行匹配不到；统一强制 UTF-8
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from film_common import load_meta, normalize_tag  # noqa: E402
import mod_generate  # noqa: E402
import mod_qc_repair  # noqa: E402
import mod_scale_crop  # noqa: E402
import render as render_mod  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--first-frame", default="",
                    help="首帧图（分段续接用）；指定时才把参考图缩放到 --size")
    ap.add_argument("--size", default="544x960")
    ap.add_argument("--model-quant", type=render_mod.normalize_main_quant,
                    choices=tuple(render_mod.DIT_QUANTS),
                    default=render_mod.DEFAULT_MAIN_QUANT,
                    help="主模型精度：int4-w4a4 / int4-w4a8 共用同一份 INT4 权重，"
                         "仅运行时激活量化不同；int8 使用 INT8；旧值 int4 等同 int4-w4a4")
    ap.add_argument("--language-quant", "--voice-quant", dest="language_quant",
                    choices=("int4", "int8"), default="int4")
    ap.add_argument("--spark", choices=("on", "off"), default="on")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--tag", default="")
    ap.add_argument("--probe", action="store_true",
                    help="只渲首窗 124 帧供人工确认，不进后续模块")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tag = normalize_tag(args.tag or os.path.splitext(os.path.basename(args.audio))[0])

    gen = argparse.Namespace(
        image=args.image, audio=args.audio, prompt=args.prompt,
        first_frame=args.first_frame, size=args.size,
        seed=args.seed, tag=tag, probe=args.probe, out="", timeline="",
        model_quant=args.model_quant, language_quant=args.language_quant, spark=args.spark)
    mod_generate.run(gen)
    if args.probe:
        return

    qc = argparse.Namespace(video="", tag=tag, out="", gate=0.15, audio_ref="")
    qc_video = mod_qc_repair.run(qc)

    deliver = argparse.Namespace(video=qc_video, tag=tag, out=args.out, target="auto")
    final = mod_scale_crop.run(deliver)

    meta = load_meta(tag)
    print(f"\n=== 完成: {final} ===")
    print(json.dumps({"master_qc": (meta.get("qc") or {}).get("result"),
                      "final_qc": meta.get("final_qc")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
