#!/usr/bin/env python3
"""模块 2 · 画面质检修复：质检 + 自动修复。

输入：任意视频；不指定 --video 时用该 tag 的生成母版 master.mp4。
质检项：亮度/颜色/对比度漂移、接缝亮度与内容连续性、锐度曲线、冻结/重复帧、
单帧异常/闪帧、闪烁、音频时长/响度/削波/静音段；能识别为该 tag 产物时自动
校验与源音频的一致性（相关度、延迟、响度差）。
输出：通过质检的视频路径（或自动修复后的结果）
  - 无需归正：沿用原视频；
  - 做了亮度/接缝/锐度/音频修复：out/film_<tag>_work/qc_fixed.mp4。

自动修复覆盖：亮度慢变漂移（gamma）、亮度接缝台阶与亮度闪烁（逐帧亮度平滑）、
锐度下降/锐度闪烁（对偏软帧自适应 unsharp）、音频削波/真峰值（limiter）。
冻结/闪帧、颜色漂移、接缝内容跳变、缺音轨/时长不一致等结构性或不可逆问题仍只报告。
"""
import argparse
import os
import shutil
import sys
import time

from film_common import (HERE, artifact_key, ensure_work, load_meta,
                         fmt_duration, log_info, qc_checks_text, qc_source_audio,
                         qc_status_zh, resolve_meta_video, run_qc,
                         seams_from_meta, sh, tag_from_video, update_meta)
from qc_video import (AUDIO_CLIP_FAIL, AUDIO_TP_FAIL, FLICKER_LUMA_FAIL,
                      FLICKER_SHARP_FAIL, FLICKER_SHARP_RANGE_FAIL)


def build_parser():
    ap = argparse.ArgumentParser(description="画面质检修复模块")
    ap.add_argument("--video", default="", help="输入视频；留空用 --tag 的生成母版")
    ap.add_argument("--tag", default="", help="产物 tag（用于定位母版与保存 meta）")
    ap.add_argument("--out", default="", help="有修复时的输出路径，默认 work/qc_fixed.mp4")
    ap.add_argument("--gate", type=float, default=0.15,
                    help="允许的亮度慢变漂移门槛（默认 0.15）")
    ap.add_argument("--audio-ref", default="",
                    help="源音频路径；留空时该 tag 的产物自动用生成时的源音频")
    return ap


def resolve_input(args):
    if args.video:
        video = os.path.abspath(args.video)
        if not os.path.isfile(video):
            sys.exit(f"输入视频不存在: {args.video}")
        tag = args.tag or tag_from_video(video)
        return tag, video, load_meta(tag)
    if not args.tag:
        sys.exit("缺少 --tag 或 --video：请指定要质检的视频，或指定已生成母版的 tag")
    meta = load_meta(args.tag)
    video, key = resolve_meta_video(meta, ["master", "probe"])
    if not video:
        sys.exit(f"未找到 tag={args.tag} 的生成母版或试渲视频，"
                 "请先运行生成模块，或显式指定 --video（确认 tag 与生成时一致）")
    if key == "probe":
        print(f"提示：tag={args.tag} 仅有试渲视频（未生成完整母版），本次改用 {video}",
              flush=True)
    return args.tag, video, meta


def _log_qc_summary(qc, gate=None):
    verdict = qc.get("verdict", "UNKNOWN")
    drift = qc.get("drift", 0)
    log_info(f"质检结论：{verdict}（{qc_status_zh(verdict)}）")
    log_info(f"慢变漂移：{drift:+.1%}"
             + (f"（自动归正门槛 {gate:.0%}）" if gate is not None else ""))
    log_info(f"锐度末/首：{qc.get('sharp_ratio', 0):.2f}；"
             f"接缝亮度超标 {len(qc.get('seam_fail') or [])} 个；"
             f"不通过 {len(qc.get('failures') or [])} 项 / "
             f"警告 {len(qc.get('warnings') or [])} 项")
    checks = qc_checks_text(qc)
    if checks:
        log_info("各项结论：" + checks)


def _video_repair_flags(qc):
    """返回 (需要平滑亮度, 需要自适应锐度)。"""
    seams = qc.get("seams") or {}
    flicker = qc.get("flicker") or {}
    sharpness = qc.get("sharpness") or {}
    luma_flicker = float(flicker.get("luma_rel") or 0) > FLICKER_LUMA_FAIL
    sharp_flicker = (float(flicker.get("sharp_rel") or 0) > FLICKER_SHARP_FAIL
                     or float(flicker.get("sharp_range") or 0) > FLICKER_SHARP_RANGE_FAIL)
    return (bool(seams.get("bright_fail")) or luma_flicker,
            sharpness.get("status") == "FAIL" or sharp_flicker)


def _audio_repairable(qc):
    """只有削波/真峰值超限走 limiter；静音、缺音轨、时长不一致等不冒充可修。"""
    a = qc.get("audio") or {}
    if a.get("status") != "FAIL":
        return False
    clip = float(a.get("clip_ratio") or 0.0)
    tp = a.get("true_peak")
    return clip > AUDIO_CLIP_FAIL or (tp is not None and float(tp) > AUDIO_TP_FAIL)


def _cleanup_repair_temps(work, keep):
    """清掉本次/历史自动修复的中间视频，最终只留下一个质检成片。"""
    keep = os.path.abspath(keep) if keep else ""
    removed = []
    for name in ("n1.mp4", "n2.mp4", "autofix_video_1.mp4",
                 "autofix_video_2.mp4", "autofix_audio.mp4"):
        p = os.path.abspath(os.path.join(work, name))
        if p == keep or not os.path.isfile(p):
            continue
        try:
            os.remove(p)
            removed.append(name)
        except OSError as e:
            log_info(f"清理自动修复中间视频失败：{name}（{e}）")
    return removed


def run(args):
    t_all = time.time()
    tag, video, meta = resolve_input(args)
    work = ensure_work(tag)
    known = artifact_key(meta, video)
    seams = seams_from_meta(meta, artifact=known) if known else []
    audio_ref = ((getattr(args, "audio_ref", "") or "").strip()
                 or qc_source_audio(meta, tag, video))

    print(f"\n=== ② 画面质检修复模块开始｜tag={tag}｜{time.strftime('%H:%M:%S')} ===", flush=True)
    log_info(f"输入视频：{video}")
    log_info("识别来源：" + (f"当前 tag 的 {known} 产物" if known else "未关联当前 tag，按通用视频处理"))
    log_info("接缝检查：" + (f"{len(seams)} 个位置" if seams else "没有可用接缝信息，将跳过接缝项"))
    log_info("源音频参考：" + (audio_ref or "未提供或未识别，跳过源音频一致性检查"))
    print(f"[1/2] 画面质检开始（{os.path.basename(video)}）；逐项明细实时输出如下", flush=True)
    qc, verbose = run_qc(video, seams=seams, audio_ref=audio_ref, stream=True)
    drift = qc.get("drift", 0)
    _log_qc_summary(qc, gate=args.gate)

    current = video
    repaired = False
    repairs = []
    if abs(drift) > args.gate:
        print(f"[2/2] 自动亮度归正：慢变漂移 {drift:+.1%} 超过门槛 {args.gate:.0%}", flush=True)
        for i, (gmax, name) in enumerate(((1.55, "n1"), (1.30, "n2")), 1):
            nxt = os.path.join(work, f"{name}.mp4")
            log_info(f"第 {i} 遍归正：gmax={gmax}，输入 {os.path.basename(current)} → 输出 {os.path.basename(nxt)}")
            t0 = time.time()
            r = sh([sys.executable, os.path.join(HERE, "norm_light.py"),
                    "-i", current, "-o", nxt, "--gmax", gmax])
            if r.returncode != 0:
                log_info("归正失败，保留当前视频")
                break
            qc, verbose = run_qc(nxt, seams=seams, audio_ref=audio_ref, stream=True)
            current = nxt
            repaired = True
            repairs.append(f"亮度 gamma 归正(gmax={gmax})")
            drift = qc.get("drift", 0)
            log_info(f"第 {i} 遍归正完成，耗时 {fmt_duration(time.time() - t0)}；"
                     f"漂移 {drift:+.1%}，判定 {qc.get('verdict')}（"
                     f"{qc_status_zh(qc.get('verdict'))}）")
            if abs(qc.get("drift", 0)) <= 0.08:
                log_info("漂移已进入安全区（≤8%），不再做下一遍")
                break
        _log_qc_summary(qc, gate=args.gate)
    else:
        print(f"[2/2] 无需亮度归正：慢变漂移 {drift:+.1%} 在门槛 {args.gate:.0%} 内", flush=True)

    # 画面自动修复：接缝亮度/亮度闪烁用逐帧亮度平滑；锐度下降/锐度闪烁对偏软帧自适应 unsharp。
    for attempt in range(1, 3):
        need_luma, need_sharp = _video_repair_flags(qc)
        if not (need_luma or need_sharp):
            break
        labels = []
        if need_luma:
            labels.append("亮度接缝/闪烁")
        if need_sharp:
            labels.append("锐度下降/锐度闪烁")
        nxt = os.path.join(work, f"autofix_video_{attempt}.mp4")
        print(f"[2/2] 自动修复画面（{' + '.join(labels)}）："
              f"{os.path.basename(current)} → {os.path.basename(nxt)}", flush=True)
        cmd = [sys.executable, os.path.join(HERE, "qc_autofix.py"),
               "--input", current, "--output", nxt]
        if need_luma:
            cmd += ["--luma-smooth"]
        if need_sharp:
            cmd += ["--sharpen"]
        t0 = time.time()
        r = sh(cmd)
        if r.returncode != 0 or not os.path.isfile(nxt):
            log_info("画面自动修复失败，保留当前视频")
            break
        current = nxt
        repaired = True
        repairs.append("画面：" + " + ".join(labels))
        qc, verbose = run_qc(nxt, seams=seams, audio_ref=audio_ref, stream=True)
        _log_qc_summary(qc, gate=args.gate)
        log_info(f"画面自动修复完成，耗时 {fmt_duration(time.time() - t0)}；"
                 f"判定 {qc.get('verdict')}（{qc_status_zh(qc.get('verdict'))}）")
        if qc.get("verdict") == "PASS":
            break

    # 音频削波/真峰值：限幅并轻微补偿增益；源音频相关性仍会由上面的一致性检查复核。
    if _audio_repairable(qc):
        nxt = os.path.join(work, "autofix_audio.mp4")
        print("[2/2] 自动修复音频：削波/真峰值超限 → alimiter(limit=0.55) + 1.8dB", flush=True)
        t0 = time.time()
        r = sh(["ffmpeg", "-y", "-v", "error", "-i", current,
                "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy",
                "-af", "alimiter=limit=0.55:level=false:latency=true,volume=1.8dB",
                "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", nxt])
        if r.returncode != 0 or not os.path.isfile(nxt):
            log_info("音频自动修复失败，保留当前视频")
        else:
            current = nxt
            repaired = True
            repairs.append("音频：alimiter 0.55 + 1.8dB")
            qc, verbose = run_qc(nxt, seams=seams, audio_ref=audio_ref, stream=True)
            _log_qc_summary(qc, gate=args.gate)
            log_info(f"音频自动修复完成，耗时 {fmt_duration(time.time() - t0)}；"
                     f"判定 {qc.get('verdict')}（{qc_status_zh(qc.get('verdict'))}）")

    if qc.get("verdict") != "PASS":
        log_info("自动修复后仍有不通过项：" +
                 "；".join(qc.get("failures") or ["详见上方质检明细"]))
        log_info("自动修复覆盖：亮度漂移、接缝亮度、亮度/锐度闪烁、锐度下降、音频削波/真峰值；"
                 "冻结/闪帧、颜色漂移、接缝内容跳变、缺音轨/时长不一致等仍只报告")

    # 统一产物命名：修复过就落成 qc_fixed.mp4，方便下游和用户查找
    if repaired:
        qc_video = os.path.abspath(args.out) if args.out else os.path.join(work, "qc_fixed.mp4")
        if os.path.abspath(current) != os.path.abspath(qc_video):
            if os.path.exists(qc_video):
                os.remove(qc_video)
            shutil.move(current, qc_video)
    else:
        qc_video = video
        if args.out and os.path.abspath(args.out) != os.path.abspath(video):
            shutil.copy2(video, args.out)
            qc_video = os.path.abspath(args.out)

    removed_temps = _cleanup_repair_temps(work, qc_video)
    if removed_temps:
        log_info("已清理自动修复中间视频：" + "、".join(removed_temps)
                 + f"；最终只保留 {os.path.basename(qc_video)}")

    old_qc_video = (meta.get("artifacts") or {}).get("qc_video")
    changed = (not old_qc_video) or (os.path.abspath(old_qc_video) != os.path.abspath(qc_video))
    arts = dict(meta.get("artifacts") or {})
    arts["qc_video"] = qc_video
    if changed:
        arts["final"] = None
    update_meta(tag,
                artifacts=arts,
                qc={"source": video, "video": qc_video, "repaired": repaired,
                    "gate": args.gate, "repairs": repairs, "result": qc},
                final_qc=(None if changed else meta.get("final_qc")),
                delivery=(None if changed else meta.get("delivery")))
    if repaired:
        log_info(f"自动修复后的质检视频：{qc_video}")
    else:
        log_info("本次未修改画面，沿用输入视频"
                 + (f"（另存到 {qc_video}）" if os.path.abspath(qc_video) != os.path.abspath(video) else ""))
    if changed:
        if old_qc_video:
            log_info("质检结果已变化，旧的最终交付标记已清除；需要重新运行缩放裁剪")
        else:
            log_info("已登记质检产物；下一步可以运行缩放裁剪")
    log_info(f"模块总耗时：{fmt_duration(time.time() - t_all)}")
    print(f"\n=== 产物: {qc_video} ===", flush=True)
    return qc_video


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
