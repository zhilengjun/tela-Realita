# 提示词规范

三个模板直接抄：`prompts/prompt_refa2v_tight.txt`（音频驱动）、`prompts/prompt_ref2va.txt`（自己念）、
`prompts/prompt_refa2va.txt`（音色参考）。**换图不重写提示词 = 整片变场景**，见 [`try/dev/README.md`](../try/dev/README.md) 坑 1。

## 结构：五段，顺序别改

```
subject_definitions:   <Picture 1> 是什么、<Subject 1> 是谁、<Audio 1> 是音色还是整轨
summary:               一句话概括（带 [reference generation + audio reuse] 这类标签）
retention_analysis:    <Picture 1> / <Subject 1> / <Audio 1> 各自要保留到什么程度
detailed_description:  [Shot 1] Static Shot. 动作、说话、镜头约束
overall_soundscape:    环境声；Ref2VA / RefA2VA 会真的按它生成音频
non_diegetic_music:    N/A 或具体配乐
```

> 官方原始格式是 `global_text` + `segments[]`（每段一条 `motion_text`，按 17 帧切换），
> tela 走不通——一条 prompt 管整片，` || ` 只在开窗时按窗分且未验证。
> 所以长片只能写一次性静态描述，动作靠音频带。源样例在 `<SenseNova-Realita 目录>/examples/examples.json`。

## 三个标签写什么

| 标签 | 必须写清楚 |
|---|---|
| `<Picture 1>` | **你实际那张图**的景别、主体位置、背景元素、光照；并注明 `it is not a literal video frame`（它是分镜参考，不是首帧；不输入 `--first-frame` 时无需对齐画幅或裁剪） |
| `<Subject 1>` | 只写图里看得见的：脸、发、服装、饰品、手的位置、手上有没有东西 |
| `<Audio 1>` | 整轨复用写 `fully_copy` / `reused 1:1`；只借音色写 `providing vocal timbre … the original signal is not copied` |

## 台词与音色

- 台词放 `<d>[Chinese] 文本</d>`，前面写清音色（`a soft, warm, mid-high-pitched young female voice`）。
- RefA2VA 要同时写"音色跟 `<Audio 1>`"和"原信号不复制"，否则模型会去复读参考音轨。
- Ref2VA 没有参考音色，音色唯一来源就是这句描述——写得越具体，越不容易变成随机声音。

## 六条经验

1. **别写物体类比**：`as if holding a sword` 会真画出剑。只写肢体在哪。
2. **手向身体中线合拢的姿势最难切**（clasped hands / 抱臂 / 抱肩）。当静止起始姿势没问题，但不能指望它做往返动作；要动先给叉腰、护胸这类中间高度。
3. **手臂出画或被长袖遮挡时姿势不稳**，半身构图尤其。
4. **负面写在正面里**（`no flowers in the foreground`），不用 `--prompt-neg`；**只写一次**，别在 `detailed_description` 再复述一遍——复述反而把前景花画出来。
5. 验收看切换后 0.708 s 内新姿势是否清晰、旧姿势是否消失。四种失败型：Residual（整窗停在上个动作）、Blend（换了一半）、Substitution（出来个像的）、Late（切对了但超时）。
6. **唱歌是独立场景**，见下一节。

## 歌曲音频（人声 + 伴奏）

与说话的唯一实质差别：音轨里有第二路信号（伴奏）。三处必改，其余照抄 `prompts/prompt_refa2v_sing.txt`：

| 位置 | 改法 |
|---|---|
| `<Audio 1>` | `a real human singing a melodic vocal line over a music backing`，仍标 `fully_copy` |
| `overall_soundscape` | 把伴奏写出来（`a close-miked lead vocal sits on top of a music backing`）。**不写，模型按清唱理解** |
| `detailed_description` | `sings along to the backing music` ＋口型 `opens wider on sustained notes and closes on short ones` ＋头部 `head tilts and sways slightly`。**肩和手保持不动**——clasped 姿势跟着节拍晃必崩 |

**预处理**：立体声 48 kHz 直接喂（tela 自己转单声道）；长度不足网格就 `apad` 补静音到目标帧数（141 帧 = 5.875 s），**别削帧去凑音频**。

**口型上限（实测，同一参考图同一机位）**：

| 指标 | 唱歌 141 帧 | 说话 124 帧（两次） |
|---|---|---|
| 口部波动 | 6.64 | 5.85 / 4.72 |
| 帧间动态 | 2.06 | 1.26 |
| 口部开合 vs 音量 相关性 | 0.35 | 0.07 / 0.46 |
| 强声段 / 弱声段 张口比 | 1.09 | 1.03 / 1.10 |

读法：**嘴的张合幅度、以及"跟音量走"的程度，都落在说话场景的同一区间**（相关 0.35 夹在 0.07~0.46 之间，张口比 1.09 夹在 1.03~1.10 之间）。唱歌不会因为音高更长就张得更大——这是模型的口型上限，不是唱歌专属缺陷。画面"像在唱"靠的是头部律动（帧间动态 1.6 倍）和构图，不靠嘴。

**长歌**：>15 s 走分段，每段切原曲对应片段。切点尽量落乐句间隙——接缝落在有声段容易被听出来（此条未验证）。

**验收**：口部波动 >5、帧间动态 ≥1.8、vsref <35。

## 最小可用提示词

参考图 + 说话，四件事写全：① 景别机位与参考图一致；② 主体外观与手的位置写死在参考姿态上；
③ `<Audio 1>` 标明整轨复用；④ 收尾 `No camera move, no zoom out, no cut, and no new subject or object enters the frame.`
