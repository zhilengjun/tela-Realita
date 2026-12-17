# 归档：手动档 / CLI 背景 / 历史实测

> 2026-12-15 从主 README 归档。日常出片只用网页工作台，见 [`../README.md`](../README.md)
> 和 [`../docs/sop.md`](../docs/sop.md)。这里保留命令行手动用法、模型家族背景、历史实测数据，
> 供复现实验或结果归因时查阅，生产时不用看。
> tela 工程用法见随 tela 发布的文档（`tela render --help`）。

本目录还存放 5 个已废弃的旧脚本（链式分段与一次性实验，与网页工作台无关）：

| 脚本 | 干什么 |
|---|---|
| `make_video.py` | 旧链式分段流水线：切音频 → 逐段渲染 → 拼接 → 质检（带 `--resume` / `--dry-run`），已废弃 |
| `stitch.py` | 旧拼接：流式、逐缝 4 帧 75/25 交叉混合、亮度对齐 |
| `probe.py` | 旧质检：流式扫描接缝跳变与段内分布 |
| `vocal_segments.py` | 一次性实验：检测歌曲里的人声区间（决定开口/闭口） |
| `degrade_probe.py` | 一次性实验：逐段量锐度、高频、色偏、亮度，检测链式衰减 |

注意：这些脚本内部 import `render.py`（在 `../scripts/`），直接运行会报模块路径错误；
复现旧实验需把它们移回 `scripts/` 或设置 `PYTHONPATH=../scripts`。

---

## 环境与模型（CLI 手动档）

```
tela      `tela` 命令（PATH 中；0.5.23，abi v5，单二进制）
模型根     `$COMFYUI_MODELS`（或 `$TELA_MODELS`）
主模型    diffusion_models/minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors
固定参数   544x960 / lcm / 4 步 / shift 12/3 / dit=int8 / text=int8 / vram-budget 12gb
```

**帧数只能取 `17k+5`**：5/22/39/…/124/141/158/…/362/…。给别的数会被向上吸附，整片重画。
124 帧 = 5.17 s，362 帧 = 15.1 s。`scripts/render.py` 会自动算准。

**配套模型**（都在模型根目录下）：

| 用途 | 文件 | 目录 |
|---|---|---|
| 数字人 DiT | `minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors` | `diffusion_models/` |
| 数字人文本编码 / VAE | `qwen3vl_8b_int8_convrot` / `minimax_h3_video_vae_int8_convrot` | `text_encoders/`, `vae/` |
| 改图 | `ideogram_4.6_int8_convrot.safetensors`（**0.5.21 起可用，已实跑**） | `diffusion_models/` |
| 放大 | `relayvsr_x2_lightx2v_int8_convrot` + `relayvsr_flash_vae_x2_fp32` | `diffusion_models/`, `vae/` |

---

## 三种用法（CLI 直接调 render.py）

Realita 按"喂不喂音频、要不要它自己说话"分三种，命令只差 `--audio`：

| 任务 | 输入 | 参数 | 用在哪 |
|---|---|---|---|
| **RefA2V**（主力） | 图 + 音频 | `--audio seg.wav` | 已有配音，只管对口型（网页工作台走这条） |
| **Ref2VA** | 图 + 文本 | `--audio generate` | 让它按提示词自己念台词、自己配音 |
| **RefA2VA** | 图 + 文本 + 音色样本 | `--audio generate --ref-audio voice.wav` | 指定音色念**新**台词（不复用原音轨） |

```bash
# RefA2V：音频驱动（最常用）
cd /e/Tela/tela-Realita
python scripts/render.py --image ref.png --audio seg1.wav --frames 124 -o out/p1.mp4

# Ref2VA：纯文本，模型自己念
python scripts/render.py --image ref.png --audio generate \
  --prompt prompts/prompt_ref2va.txt --frames 124 -o out/r2va.mp4

# RefA2VA：文本 + 音色参考（--ref-audio 会变成 <Audio 1>）
python scripts/render.py --image ref.png --audio generate \
  --ref-audio voice.wav --prompt prompts/prompt_refa2va.txt --frames 124 -o out/r2ava.mp4
```

实测（124 帧，同图同种子）：RefA2V 34.8 s / Ref2VA 39.1 s / RefA2VA 40.6 s。
音色参考确实生效：参考音轨中位 F0 250 Hz，RefA2VA 出 235 Hz，Ref2VA（纯文本自由发挥）出 296 Hz。
（F0 只在同素材内做相对比较，不能用来判定性别、年龄或语种——女声/童声本来就会落在 100~130 Hz。）

---

## 提示词写法（详细规则）

> 网页工作台填表时直接看 [`../docs/sop.md`](../docs/sop.md) §3 即可，那里是同一套规则的精简版。

写错提示词的代价是"整片变成另一个场景"，参数救不回来。模板直接用：

- `../prompts/prompt_refa2v_tight.txt` — RefA2V（音频 1:1 复用，写明 `fully_copy`）
- `../prompts/prompt_ref2va.txt` — Ref2VA（台词写在 `<d>[Chinese] …</d>` 里）
- `../prompts/prompt_refa2va.txt` — RefA2VA（音色参考，写明原音轨不复制）
- `../prompts/prompt_refa2v_sing.txt` — RefA2V 唱歌版（人声+伴奏，三处必改、口型上限见 `../docs/prompt.md` 末节）

改写时守住六条：

1. **`<Picture 1>` 必须描述你实际那张图**——景别、主体位置、背景元素、光照。抄别的样例是最高频错误。
2. `<Picture 1>` 是"分镜参考"，要写 `it is not a literal video frame`。
3. `<Subject 1>` 只写图里看得见的东西：脸、发、服装、饰品、手的位置、手上有没有东西。
4. 收尾固定加 `Static Shot … No camera move, no zoom out, no cut, and no new subject or object enters the frame.`
5. 负面写在正面里（`no flowers in the foreground`），不要用 `--prompt-neg`。
6. 别写"像什么"（`as if holding a sword` 会真画出剑），只写肢体在哪。

五段结构（`subject_definitions` / `summary` / `retention_analysis` / `detailed_description` / `overall_soundscape`）
照模板抄，别改顺序。更细的规范见 [`../docs/prompt.md`](../docs/prompt.md)。

---

## 前置：改图（Ideogram 4.6）——0.5.21 起本机可用

> **结论（2026-12-15 更新）：已实跑通过。** 原先"v0.5.20 未编译 Ideogram"的结论已作废。
> 本机 0.5.21 二进制（当日替换）已含该家族（PR #299，v0.5.20→v0.5.21 区间合入），
> `tela.dll` 内 `ideogram` 9 处；三件套权重本机齐全（9.0 GB DiT + 8.8 GB Qwen3-VL + 321 MB Flux.2 VAE）。
> 实测：768×1344 舞台图换道具（麦克风→白玫瑰），`--snapback on` 锁死脸/衣服/舞台，
> **11.9 s / 峰值 11.0 GiB / exit 0**，无接缝。
> 注意 `--snapback` 不在 `render --help` 通用列表里（家族专属参数），自检优先
> `grep -c -a ideogram tela.dll`，或直接跑一条。其余新特性见 [`dev/v0.5.21.md`](dev/v0.5.21.md)。

模型 `diffusion_models/ideogram_4.6_int8_convrot.safetensors`，
固定 `--steps 12`、`--sampler euler`，CFG-free（**不能传 `--cfg` / `--prompt-neg`**）。

```bash
M=${COMFYUI_MODELS:-$TELA_MODELS}
T=tela

# 只改局部（换道具/表情/衣服），其余锁死
$T render --checkpoint $M/diffusion_models/ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --ref portrait.png --snapback on \
  --steps 12 --seed 42 \
  --prompt "Replace the white cup with a glass of iced tea. Keep her face, dress and the cafe completely unchanged." \
  -o edit.png

# 整幅重画（换背景 / 改光照）→ 关掉 snapback，这时才给 --size
$T render --checkpoint $M/diffusion_models/ideogram_4.6_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --ref portrait.png --snapback off \
  --size 1024x1408 --steps 12 --seed 42 \
  --prompt "Keep the same woman and pose, turn the plaza behind her into a rainy neon night." -o night.png
```

- `--snapback on` = 未改动区域锁回原图（无缝），**此时不要传 `--size`**，也别套 `--preset ideogram4.6`。
- 提示词里显式写"哪些保持不变"，改动会收得更紧。
- 多参考：第一个 `--ref` 给人物，第二个给服装，提示词里用 "the first image / the second image" 指代。
- 结果自带 `tEXt` 元数据，`tela render --from edit.png` 可 1:1 重放或只改一个参数。

---

## 后置：放大（生产默认 Lanczos，RelayVSR 已否决）

**生产默认 ffmpeg Lanczos 放大**，一步到位且像素稳定。**先拼好整片再放大一次**，不要每段各放一次。

```bash
# 交付 1080x1920：768x1344 → 先按高度放大再左右各裁 9 px（损失 1.6% 宽度，不伤主体）
ffmpeg -i out/master.mp4 -vf "scale=1098:1920:flags=lanczos,crop=1080:1920:9:0" \
  -c:v libx264 -crf 16 -preset medium -pix_fmt yuv420p -c:a copy -movflags +faststart out/final.mp4
```

RelayVSR（`--upscaler relayvsr:interval=5`）单帧锐度可到 Lanczos 的 **2.56x**，但生成式机制
每几帧重想一次纹理，**静止区域逐像素时间波动比 Lanczos 高 13~30%**，长片观感"像素不稳"，
已实测被否决（2026-12-14，136 s 舞台片）。只用于：静态单图放大、或用户点名的英雄镜头。
另有红线：**768×1344 输入（输出 4.1 MP）在 4070 上必死锁**（症状：GPU SM 99% 但功耗 <60 W、
日志停在模型加载一行），规避方法是先压 544×960 再放大。详见 `dev/upscale.md`。

以下为 RelayVSR 历史实测，仅供选型参考：

**必须知道的默认值问题**：`interval` 默认 15 会在每 15 帧（0.625 s）露一次锐度尖峰，
逐帧锐度按相位起伏 **23%**——长片看会有细密的"呼吸感"。改成 5 后尖峰降到 **4.9%**，
同时整体更锐 11%，代价只是慢 40%：

| interval | 141 帧耗时 | 每帧 | 锐度（拉普拉斯） | 相位脉冲 |
|---:|---:|---:|---:|---:|
| 15（默认） | 10.98 s | 0.078 s | 672 | **23.2%** |
| **5（推荐）** | 15.42 s | 0.109 s | **745** | **4.9%** |
| 1（英雄镜头） | 42.73 s | 0.303 s | 830 | 0 |

耗时随帧数线性：362 帧（15 s，480×864→960×1728）28.4 s。按 interval=5 外推，
**60 s 片约 2.6 分钟，20 分钟片约 52 分钟**；interval=15 分别是 1.9 分钟 / 37 分钟。

- 画质确实不是插值：拉普拉斯方差 7.5 → 25.7（bicubic → relayvsr），睫毛、虹膜纹理、唇纹可辨，色调不变（均值 130.3 → 131.6）。
- `:detail=0.85` 比默认 1.0 略软，差异细微；默认值不算过度锐化，可不调。
- 显存紧时 `--vram-budget 3gb` 结果逐像素一致；SeedVR2 更锐但要 18 GB，本机未下载。
- `--upscaler` 是解码后重采样，不会长出新细节；要真细节得用 `--latent-upscaler`（SelfLift，见下）。

**SelfLift（生成期放大）**：`--latent-upscaler <权重:4+2:size=WxH>`，两段采样（底段生成 + 抬升段），
`--steps` 必须等于两段之和；权重 691 MB 在 `latent_upscale_models/`。实测舒适区 ≤10 s，
20 s 单趟会出现速度崩塌（每帧 DiT 0.94→2.69 s）与构图漂移。长片正路仍是窗口化 + 后置 Lanczos。
详见 `dev/realita.md` §13~§15。

---

## 效率基线（手动档标定数据）

### 分辨率：官方 768p，本机默认 544×960

官方默认 **768p**——竖屏 **768×1344**、横屏 **1344×768**，宽高**必须是 32 的倍数**。`examples.json` 里就这两种（22 条竖、8 条横），没有第三种。

`../scripts/render.py` 默认 **544×960**（0.50 MP，约 768p 面积的 1/2.2），12 GB 显存只用 10.1 GB。三点注意：

- **544×960 不是官方比例**：768:1344 = 4:7，544:960 = 0.5667，比 9:16 宽 0.74%。这只是为了 1080×1920 交付时的放大友好；要严格 4:7 用 512×896（0.46 MP）或 384×672（0.26 MP）。
- **亮度台阶要按分辨率重量**：544×960 上段间原始差 ≈2.5 灰阶，`--lift 2` 后台阶 −0.43（480×864 是 +0.06）。uint8 输出使 lift 只能整灰阶生效，2.47 和 2 编码后字节相同——别指望小数微调。

**要做到 1080×1920 交付**，直接从下面选，别事后拉伸（124 帧实测）：

| 分辨率 | 比例偏离 9:16 | 面积 | 耗时 | 峰值显存 | 放大到 1080×1920 |
|---|---:|---:|---:|---:|---|
| 480×864 | +1.2%（5:9） | 0.41 MP | 34.8 s | 10.4 GB | 2.25× / 2.22×，不等比 |
| **544×960（默认）** | **+0.74%** | 0.50 MP | 47.6 s | 10.1 GB | 1.985× / 2.000× |
| 576×1024 | 0（精确 9:16） | 0.56 MP | 54.0 s | 10.2 GB | 1.875× / 1.875×，等比 |

- **默认 544×960**：最接近 540×960 的合法值（宽 +4 px、高正好 960），放大时横向 1.985×、纵向 2.000×，差 0.75% 肉眼看不出。机时 9.2 s/成片秒。
- **要绝对干净就 576×1024**：精确 9:16，放大成 1080×1920 是单一半径 1.875×，代价是机时 +14%（相对 544×960）。
- 参考图要按目标比例准备：把原图裁成 9:16（或 0.5667）再缩到目标尺寸，别拿别的比例的图硬塞——`--ref` 会被拉伸到 `--size`。

| 帧数 | 时长 | 分辨率 | 耗时（dense） | 每成片秒 |
|---:|---:|---|---:|---:|
| 124 | 5.17 s | 480×864 | 34.8 s（spark 31.1 s） | 6.7 |
| **124** | **5.17 s** | **544×960（默认）** | **47.6 s** | **9.2** |
| 158 | 6.58 s | 480×864 | 46.4 s | 7.0 |
| 260 | 10.83 s | 480×864 | 87.3 s | 8.1 |
| 362 | 15.1 s | 480×864 | 141.4 s | 9.4 |

换分辨率的成本近似 ∝ 像素数（544×960 比 480×864 贵 37%）；网页工作台的耗时预估按像素数折算。

- **`--spark on` 直接开**：默认是关的，开了快 11%。tile 上限 2589 帧（108 s）@480×864，按面积折算 544×960 约 2056 帧（86 s）。
- 长片按线性外推（544×960）：60 s ≈ 11 min，5 min ≈ 55 min，20 min ≈ 3.1~3.6 h。
- 峰值显存恒定 10.3~10.6 GB，与时长无关。
- 想更快只有三个旋钮：降分辨率（成本 ∝ 像素）、加卡、换 LightX2V FP8 栈。4 步已是地板。
- 4 步 + `shift 12/3` 是实测最优点：6 步只慢 50%、画面无实质收益；`5/3` 偏灰。

---

## 别做这些（CLI 手动档踩坑，都实测过）

1. `--first-frame` 锁整段构图 —— 只买 4 帧，第 4→5 帧跳 49（接缝的 40 倍）。它只适合"接着上一段尾帧续播"。
2. `--keyframe-until` —— 4 步蒸馏上完全无效，输出 md5 与不传一致。
3. `--pins` 换好口型 —— 11 点锚定能把偏差压到 4.8，但口型张合掉 47%。
4. 亮度 `+2i` 线性阶梯外推 —— 拟合自 2~3 段，233 段时第 232 段被抬 +464 灰阶变全白。段数 >4 用 `--auto-lift`。
5. `tela serve` / `--shots` 省时间 —— 实测只快 9%，且 HTTP 不收音频路径。
6. 开窗配 `warmup:4:5` 或 `--window-rope global` —— 4 步要用 `warmup:2:5`，rope 必须 `local`。
7. 给 `--frames` 非 `17k+5` 的数 —— 会被吸附到下一个网格，等于重画。
8. 分段降噪 —— 滤镜看不到接缝另一侧，接缝步反而升高。降噪必须在拼接后整条跑。

踩坑全过程、实验账、Realita 内部机制、还没做的实验，都在 [`dev/`](dev/README.md)。
