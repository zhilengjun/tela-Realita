# 生成流程与参数依据

对应 `scripts/render.py` / `scripts/make_video.py`。

---

## 1. 基线命令（实测可用）

```bash
tela.exe render \
  --checkpoint <模型根>/diffusion_models/minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --lora none \
  --size 480x864 --sampler lcm --steps 4 --shift 12/3 --seed 20261214 \
  --vram-budget 12gb \
  --prompt @prompts/prompt_refa2v.txt \
  --ref "ref.png:match" --audio "seg1.wav" --frames 124 \
  -o part1.mp4
```

第二段加一行 `--first-frame part1.last.png`。`keyframe_ms=58.1` 表示锚点已生效。

必须给 `COMFYUI_MODELS=<模型根>`（`render.py` 会使用）。漏了会报找不到 checkpoint。

---

## 2. 参数依据

### 步数与 shift

模型是 **4 步蒸馏**（Realita 的 `num_inference_steps: Literal["4"]`）。用 6 步只是把钱花在重复计算上：

| 配置 | 耗时 | 备注 |
|---|---|---|
| 6 步 | 46.9 s | 无实质收益 |
| **4 步 + shift 12/3** | **30.15 s** | 结构最接近 6 步（差异 2%）、锐度最高 |

官方 shift 是视频 5.0 / 音频 3.0。实测 5:3 画面偏灰、发雾；客观统计四组几乎重合（饱和 0.356~0.359、亮度 std 48.7~49.1），差异只在 4% 的结构层面，所以选 12/3 的理由是"与 6 步最接近 + 最锐"，不是"5:3 崩了"。

### 帧数网格

只接受 **17k+5**：`5, 22, 39, 56, 73, 90, 107, 124, 141, 158, 175, 192, 209, 226, 243, 260, …, 362, …, 651`，24 fps 下 124 帧 = 5.167 s、260 帧 = 10.83 s、362 帧 = 15.1 s。

**非法值会被向上吸附**（`round_up_frames()`，`native/src/models/h3/geometry.cpp`）：`--frames 20` 出 22 帧，`--frames 248` 出 **260** 帧。帧数一改，噪声调度与时序位置全变，整条片子重画——所以要比长度就精确写 17k+5，别写中间值。

### 成本模型

单趟（RTX 4070 12 GB / 480×864 / 4 步 / shift 12/3）：

| 帧数 | 时长 | 总耗时 | DiT | 峰值显存 | 秒/成片秒 |
|---|---|---|---|---|---|
| 124 | 5.17 s | 34.8 s | 27.0 s | 10654 MiB | 6.73 |
| 158 | 6.58 s | 46.4 s | 37.3 s | 10495 MiB | 7.04 |
| 260 | 10.83 s | 87.3 s | 75.0 s | 10479 MiB | 8.1 |
| 362 | 15.1 s | 141.4 s | 125.5 s | 10355 MiB | 9.4 |
| 651（`--spark on`） | 27.1 s | 232 s | 205.1 s | 10645 MiB | 8.5 |

单趟成本随帧数**超线性**（2.9 倍帧 → 4.1 倍时间），峰值显存却几乎不变。分段拼接反而更省时间
（3×124 帧 = 104 s 出 15.5 s，6.7 秒/成片秒），代价是要处理接缝。

> 124 帧早先记的是 30.2 s / DiT 21.0，同设置复测为 34.8 s / 27.0，旧值作废（见 `longvideo.md` §1）。
拟合式与长片（1 分钟~20 分钟）的完整账见 [`longvideo.md`](longvideo.md)。

**结论**（第四版，前几版都错了）：长片构图的首要变量是**提示词是否描述参考图那张画面**，不是长度。提示词对齐后，362 帧单趟的偏差是 15–17（前 10 秒），末 2 秒因 RoPE 超出 7 个 chunk 的窗口漂到 33–45。

- 默认：单趟。15 秒内 141 s，无接缝。换图必须重写提示词（`../prompt.md`）。
- 要 100% 贴参考图：`--pins` 多点锚定（11 点全程差 4.8），代价是口型张合 −47%。
- 要压末段漂移：开窗 + `--window-rope local`（对应 Realita 的滚动 RoPE），全程稳定在 34，但整体不如单趟贴。
- 分段拼接只在超过 15 秒、或需要跨段严格一致时用。

124 帧这个数字来自 RoPE 槽位：17 帧/chunk × 7 + 5 = 124（`media_rope_max_chunk_offset=7`），
不是模型上限——官方上限是 **24 小时、无帧数限制**，`4186` 只是 `examples.json` 里三条样本的长度。
长片的成本模型与选路见 [`longvideo.md`](longvideo.md)，官方机制见 [`realita.md`](realita.md)。

### 显存

`--vram-budget 12gb` 下峰值 10285（124 帧）/ 10479（260 帧）/ 10355 MiB（362 帧），权重 `19.4 GB streamed` 流式加载，attention 始终 `dense` + `qkv_chunk=4096`。**峰值几乎不随帧数变化**，所以 12 GB 卡上 15 秒也是单趟。低于 16 GB 显存时把 `--spill-dir` 指到 NVMe。

开窗（`--window-frames/--window-overlap/--window-blend`）在 15 秒以内没有必要，而且会禁用 ref-cache / step-cache / ControlNet。

---

## 3. 音频

- `--audio <path>` → `mode=forced`，音轨**逐字复现**：FFT 互相关 0.9996~0.9999，0 ms 时延。
- `--audio generate` 是另一回事（只取音色参考，相关 0.0044），不要混用。
- `--audio path:a-b` 里的 `a-b` 是**输出时间轴区间**，不是源音频偏移。多段必须先 ffmpeg 切片：

```bash
ffmpeg -y -i full.wav -ss 5.317 -t 5.317 -c:a pcm_s16le seg2.wav
```

- 拼接时音轨用**整条原始 wav** 重建（`-t 总帧数/24`），别从分段 mp4 里抠 aac，会带 ~17 ms 漂移。

---

## 4. 提示词

结构固定为 H3 的几段（见 `prompts/`）：

```
subject_definitions:  <Picture 1> 描述构图与镜头；<Subject 1> 描述人物；<Audio 1> 说明用途
summary:              一句话概括
retention_analysis:   <Picture 1>: fully_preserved / <Subject 1>: fully_preserved /
                      <Audio 1>: fully_copy
detailed_description: [Shot 1] 场景 + "speaks with lip motion fully synchronized to <Audio 1>"
overall_soundscape:   环境声
non_diegetic_music:  N/A
```

**关键**：`<Audio 1>: fully_copy`。写成"只参考音色、不复制原声"时，虽然 `--audio <path>` 仍会强制复现音轨，但模型按"重写台词"解释口型，出现对不上。`prompt_refa2v.txt` 里那版是"not copied"的旧稿，实际拍片用 `prompt_girl.txt` 的写法。

`--first-frame` 续接后，第二段画面会偏软（高频 −12%、帧间抖动 +11%）。想从源头减轻，可在第二段提示词里加重纹理描述（皮肤毛孔、发丝），但这是改生成，不是改后处理。

---

## 5. 分辨率

480×864 是当前验证过的安全区。换 736×1312 时：

1. 每段成本上升，先跑一段量时间与显存；
2. **亮度常数 +2 是 480×864 上量的**，换分辨率必须重新量一次接缝台阶（`probe.py` 看"亮度台阶"列，目标 < 0.3）；
3. 帧网格不变（只跟帧数有关），但 12 GB 显存下 736×1312×124 帧可能吃紧，先试 `--frames 107`。

---

## 6. 已核对的行为（防止重复踩坑）

- `--audio forced` 不要求引导视频：22/39/73/124 帧全部成功，限制只针对静音输入。
- `--audio` 与 `--first-frame` 可以同时用，音轨仍是 0 ms 对齐。
- 124 帧单趟不会自动开窗（日志里是 `dense` + `qkv_chunk=2048`），显存峰值与 107 帧接近。
