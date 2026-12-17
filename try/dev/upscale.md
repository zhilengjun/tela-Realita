# 放大：RelayVSR / SeedVR2

> **本机实测（2026-12-14）**：RelayVSR 可用。544×960→1088×1920 141 帧 15.4 s（`:interval=5`）、
> 峰值显存 7.1 GB（含桌面基线 1.4 GB）；362 帧 480×864→960×1728 28.4 s。SeedVR2 权重本机缺失。
>
> **两条红线（同日追加）**：
> 1. **768×1344 输入（输出 4.1 MP）必死锁**：日志停在模型加载一行后无进展，GPU SM 占用 99%
>    但功耗仅 ~50 W、温度 29 °C（正常计算 188 W / 61 °C），`--vram-budget` 12gb/8gb 均复现。
>    判据：功耗 < 60 W 即空转。规避：先 Lanczos 压到 544×960 再放大（544×960 全片 3286 帧仅 5.4 min）。
> 2. **生成式闪烁**：单帧锐度 +2.56x，但静止区域逐像素时间波动比 Lanczos 高 13~30%
>    （生成式每几帧重想一次纹理），观感"像素不稳"，用户验收否决。**锐度指标不能替代观感验收；
>    静止区域时间 RMS 才是对应指标**。生产默认 Lanczos 放大，RelayVSR 仅用于静态单图或用户点名的英雄镜头。
>
> **2026-12-16 追加 · 长片内存红线**：RelayVSR 的 `native_out` 是整段 `帧数×原生宽×原生高×3` 字节。
> 本机 x4 15 秒/360 帧（544×960）峰值显存 11.94/12 GiB、输出缓冲 8.4 GiB，虽能完成但已贴近上限；
> x2 136 秒/3269 帧输出缓冲 19.1 GiB 可正常完成；x4 136 秒需要 76.3 GiB，31 分钟无进展。
> `mod_scale_crop.py` 启动前预检：超 x2 24 GiB / x4 8 GiB 安全线直接拒绝并给建议（不是模型坏了）。

来源：tela 自带文档 `skills/tela/tasks/upscale.md`（tela 0.5.20），按实际模型改写。

**关键发现：`interval` 默认 15 不是最优**。它会在每 15 帧露一次锐度尖峰，按相位的锐度极差占均值
**23.2%**（逐帧锐度 672）；改成 5 后降到 **4.9%**、均值升到 745（+11%），耗时 10.98→15.42 s。
改成 1 是 830 / 0%，但耗时 42.7 s（3.9 倍）。生产用 5，英雄镜头用 1。

一套 `--upscaler` 覆盖两条路径：**独立放大已有文件**（`-i`，不需要 checkpoint/prompt，保留原帧率与 AAC 音轨）和**生成后链式放大**（生成完硬卸载 Stage A 再放大，3 GB 显存也能跑）。

---

## 1. 选型

| 别名 | 权重（`$COMFYUI_MODELS`） | 适合 | 4090 / 73 帧 1472×2624 |
|---|---|---|---|
| `relayvsr:x2`（默认） | `diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` + `vae/relayvsr_flash_vae_x2_fp32.safetensors` | 速度、低显存、批量 | **3.07 s**（峰值 2.6 GiB） |
| `seedvr2`（3B） | `seedvr2_3b_int8_convrot` + `seedvr2_ema_vae_fp16` | 皮肤毛孔、3D 时序一致 | 62.7 s（18.4 GiB） |
| `seedvr2-7b` | `seedvr2_7b_sharp_fp16`（自动 ConvRot INT8） | 英雄镜头、最干净毛孔 | 66.5 s（18.4 GiB） |

> 本机目前只有 RelayVSR 全套，SeedVR2 需要另外下载。缺权重时用 `relayvsr`。

---

## 2. 独立放大

```bash
# 2x 视频，保留原帧率与音轨
tela render -i clip.mp4 --upscaler relayvsr -o clip_2x.mp4

# 锐度（0~1，默认 1.0）
tela render -i clip.mp4 --upscaler relayvsr:detail=0.85 -o clip_soft_2x.mp4

# 显存极低（< 2.7 GiB，结果逐像素一致）
tela render -i clip.mp4 --upscaler relayvsr --vram-budget 3gb -o clip_2x.mp4

# 单张图（T=1）
tela render -i portrait.png --upscaler relayvsr -o portrait_2x.png
```

---

## 3. 生成后链式放大

在任意 `tela render` 命令后加 `--upscaler` 即可，tela 会自动完成 Stage A → 卸载 → 放大：

```bash
tela render \
  --checkpoint $M/diffusion_models/minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --vram-budget 3gb \
  --ref sheet.png:match --audio guide.wav --prompt @prompt.txt \
  --upscaler relayvsr:x2 -o out_2x.mp4
```

对数字人流水线来说，更省事的做法是**先拼好再接一次放大**（避免每段各放一次产生基准差异）。

---

## 4. 修饰符

`--upscaler <name|path|off>[:<modifier>...]`

- `:x2` / `:x1` / `:x4`（默认 x2）
- `:quant=int8|bf16`（默认 int8 ConvRot）
- `:vae=<filename|path>`
- RelayVSR 专属：`:detail=0..1`、`:interval=<n>`（关键帧间隔，默认 15）、`:seed=<n>`
- SeedVR2 专属：`:color-fix=lab|wavelet|adain|off`、`:batch=<4k+1>`、`:overlap=<n>`、`:tile=<px>`、`:noise=<f>`

也可直接给文件路径：`--upscaler /path/to/xxx.safetensors:x2:quant=bf16`。

---

## 5. `--latent-upscaler`（另一条路）

`--upscaler` 是在最后对**解码后的像素**做重采样；`--latent-upscaler` 是在两个采样阶段之间抬 **latent**，让第二阶段在更大尺寸上继续生成——能长出真细节，代价 2~4 倍时间。

```bash
# 拆分模式：先在 --size 跑 6 步，抬 latent，再跑 2 步
tela render ... --steps 8 \
  --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:6+2:size=1920x1088 \
  -o out_1920x1088.mp4

# 精修模式：复用成品 latent 在更大尺寸重去噪（支持窗口）
tela render ... --latent-upscaler ...:denoise=0.5:size=1920x1088
```

限制：`--steps` 必须等于 `S1+S2`；`:size` 两边须为 32 倍数；拆分模式不能与 `--window-frames > 0` 同用；开窗时需 `--cfg 1.0`。

本机 `latent_upscale_models/` 目前为空，用前需要下载对应权重。
