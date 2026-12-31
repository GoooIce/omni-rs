---
name: LFM3-Duplex Ribbon Desk
description: Daylight warm-paper full-duplex voice console engineered for 160 ms Apple Silicon Metal zero-contention operation and high-trust Side-effect gate governance.
colors:
  paper-canvas: "#F5F2EB"
  stone-rail: "#ECE7DC"
  paper-elevated: "#FDFBF7"
  paper-hover: "#E4DED0"
  hairline-light: "#D8D1C4"
  hairline-strong-light: "#B8AFA0"
  ink-primary: "#191816"
  ink-secondary: "#57534E"
  broadcast-pine: "#0F766E"
  broadcast-pine-hover: "#0B5E57"
  broadcast-pine-text: "#0F6A62"
  on-broadcast-pine: "#FFFFFF"
  escalation-cobalt: "#1D4ED8"
  ochre-amber-text: "#92400E"
  ochre-amber-graphic: "#B45309"
  vermilion-danger: "#B91C1C"
  vermilion-danger-hover: "#991B1B"
  tool-teal-text: "#0C667E"
  local2b-graphite-text: "#3D3935"
  dark-canvas: "#171614"
  dark-rail: "#1F1D1A"
  dark-elevated: "#272420"
  dark-hover: "#312D28"
  hairline-dark: "#38342E"
  hairline-strong-dark: "#524C43"
  dark-ink-primary: "#EFECE6"
  dark-ink-secondary: "#A8A298"
  dark-pine-action: "#34B3A0"
  dark-on-pine: "#0D1917"
  dark-pine-text: "#52CCB9"
  dark-cobalt-text: "#7FB2FF"
  dark-amber-text: "#F2B950"
  dark-amber-graphic: "#D99426"
  dark-danger-bg: "#C82828"
  dark-danger-text: "#F58989"
  dark-tool-text: "#5CC4DF"
  dark-local2b-text: "#D8D3C8"
typography:
  title:
    fontFamily: "\"Songti SC\", \"STSong\", \"Noto Serif CJK SC\", \"Source Han Serif SC\", Georgia, serif"
    fontSize: "17px"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "-0.01em"
  section-heading:
    fontFamily: "\"Songti SC\", \"STSong\", \"Noto Serif CJK SC\", \"Source Han Serif SC\", Georgia, serif"
    fontSize: "14px"
    fontWeight: 600
    lineHeight: 1.35
    letterSpacing: "0em"
  body:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"PingFang SC\", \"Hiragino Sans GB\", \"Noto Sans CJK SC\", \"Microsoft YaHei\", system-ui, sans-serif"
    fontSize: "15.5px"
    fontWeight: 400
    lineHeight: 1.72
    letterSpacing: "0em"
  control:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"PingFang SC\", \"Hiragino Sans GB\", \"Noto Sans CJK SC\", \"Microsoft YaHei\", system-ui, sans-serif"
    fontSize: "13.5px"
    fontWeight: 600
    lineHeight: 1.4
    letterSpacing: "0em"
  mono-metric:
    fontFamily: "ui-monospace, \"SF Mono\", \"Cascadia Mono\", \"Roboto Mono\", Menlo, Consolas, monospace"
    fontSize: "12px"
    fontWeight: 500
    lineHeight: 1.45
    letterSpacing: "0em"
rounded:
  xs: "4px"
  sm: "6px"
  md: "8px"
  pill: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
components:
  button-primary:
    backgroundColor: "{colors.broadcast-pine}"
    textColor: "{colors.on-broadcast-pine}"
    rounded: "{rounded.sm}"
    padding: "8px 16px"
    height: "36px"
  button-primary-active:
    backgroundColor: "{colors.vermilion-danger}"
    textColor: "{colors.on-broadcast-pine}"
    rounded: "{rounded.sm}"
    padding: "8px 16px"
    height: "36px"
  button-secondary:
    backgroundColor: "{colors.paper-elevated}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.sm}"
    padding: "7px 12px"
    height: "36px"
  gate-card:
    backgroundColor: "{colors.paper-elevated}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "12px 14px"
---

# Design System: LFM3-Duplex Ribbon Desk（双轨同传纸带台）

## Visual Theme & Atmosphere

**Creative North Star: "Daylight Broadcast Transcript & Task Dispatch Desk（日光暖纸广电双轨速记台）"**

`LFM3-Duplex` (`serve-p1a`) 是一个严格处于 **Operate（操作）** 模式的中文全双工实时语音工作台。界面摒弃消费级 AI 语音常见的「纯黑底 + 紫蓝发光流体球」以及旧版调试页的「冷灰底 7 张白卡堆砌」，转而从本产品的物理对象——**160 ms 因果双轨切片流、`Soft-Duck -18 dB` 软避让、45 ms 半余弦打断冲刷与 `Side-effect gate` 写操作物理审批**——长出低反光暖纸工作平面。

- **能量与氛围**：85% 面积保持安静低饱和暖中性纸面，仅把高对比语义色留给真实声学状态跃迁与高危确认，与深色 IDE 或白底文档窗口并排时具备清晰视觉边界而不刺眼。
- **分层法则（The Surfaces-Over-Cards Rule）**：全屏通栏工作区只靠 3 档微明度面块（画布 `#F5F2EB` / 旁栏与标尺槽 `#ECE7DC` / 活动签批卡 `#FDFBF7`）和 1 px 结构细线（`#D8D1C4`）组织层级，彻底取消卡片套卡片与装饰性投影。
- **性能底线（The Zero Metal Contention Rule）**：页面与本地 Apple Silicon Metal `f16` 2B 推理共享同一台设备的 GPU；严禁 WebGL、重 Canvas 着色器、大面积 `backdrop-filter: blur()` 与 60 fps `requestAnimationFrame` 常驻循环。

## Color Palette & Roles

色彩采用**日间暖纸基（Light 默认）+ 哑光暖炭回退（`@media (prefers-color-scheme: dark)` 与 `light-dark()` 双层实现）**，所有 ≤14 px 状态字与 4 类来源徽标均经 WCAG AA（≥4.5:1）对比度核验。

### Primary & Surface Hierarchy
- **日光暖纸主画布** (`#F5F2EB` / 暗色 `#171614`)：主对话阅读区背景，低眩光且适合长时间扫读。
- **暖石副面与标尺槽** (`#ECE7DC` / 暗色 `#1F1D1A`)：双轨纸带凹槽、右侧治理边栏、顶栏与诊断抽屉底面。
- **高光操作面** (`#FDFBF7` / 暗色 `#272420`)：待审批 `Side-effect gate` 卡片、活跃后台任务卡片与次级按钮。
- **炭墨结构线** (`#D8D1C4` / 暗色 `#38342E`)：唯一 1 px 区域分割线；加强线 (`#B8AFA0` / `#524C43`) 仅用于悬停或聚焦边界。
- **主次墨色文字** (`#191816` & `#57534E` / 暗色 `#EFECE6` & `#A8A298`)：主文字对比度 >15:1，次级说明与时间戳对比度 >6.3:1。

### Functional & Semantic States
- **主动作 · 广播深松绿** (`#0F766E` 配 `#FFFFFF` 5.4:1 / 暗色 `#34B3A0` 配 `#0D1917` 8.1:1)：仅用于「开始全双工通话」、健康连接点与审批「确认执行」。
- **打断 / 挂断 / 高危警戒 · 朱砂红** (`#B91C1C` 配 `#FFFFFF` 6.4:1 / 暗色按钮 `#C82828` 配 `#FFFFFF` 5.6:1，暗色文字 `#F58989` 6.8:1)：用于「结束全双工通话」、Barge-in Flush 纸带竖切线、高危 `Side-effect gate` 警示边界、丢帧告警与错误条。
- **软避让与后台提醒 · 深赭琥珀**（文字 `#92400E` 在 `#ECE7DC` 上 5.76:1、在 `#F5F2EB` 上 6.34:1；图形 `#B45309` / 暗色文字 `#F2B950` 9.2:1、图形 `#D99426`）：专用于 `Soft-Duck -18 dB` 纸带压扁段、避让微标与 `后台汇报` 语义。
- **四类回复来源归属（双模式 AA 校核，互不撞色）**：
  - `本地 2B`：暖石墨 `#3D3935`（9.4:1）/ 暗色 `#D8D3C8`（12.1:1），中性石色 tint 底（与用户松绿严格区分）；
  - `大模型接管`：钴蓝 `#1D4ED8`（5.5:1）/ 暗色 `#7FB2FF`（7.8:1），浅钴蓝 tint 底；
  - `工具回复`：深青蓝 `#0C667E`（5.9:1）/ 暗色 `#5CC4DF`（8.8:1），浅青蓝 tint 底；
  - `后台汇报`：深赭石 `#92400E`（5.76:1）/ 暗色 `#F2B950`（9.2:1），浅赭石 tint 底。

**The Single High-Priority Voice Rule.** 常规运行态不滥用高饱和红/黄；朱砂红高对比边框严格保留给正在阻塞的 `awaiting_confirmation` 写操作确认、正在发生的 Barge-in Flush、上行丢帧或断连异常。

## Typography Rules

全页坚持**零外部网络字体**，确保单文件 `include_str!` 在离线局域网与公网 HTTPS（`https://omni.iforestop.com`）下均零闪烁立即可读。

- **页眉与分区标题（中文宋体栈）**：`"Songti SC", "STSong", "Noto Serif CJK SC", "Source Han Serif SC", Georgia, serif`，`17px / 600`（主标题）与 `14px / 600`（右栏与抽屉分区头），行高 `1.3–1.35`。
  - *Android / 无宋体优雅降级*：不依赖衬线撑起信息层级，缺失宋体时自然回退至 `font-weight: 600` 系统无衬线，靠字号、字重与间距保持同等辨识度。
- **实时对话正文（人文无衬线栈）**：`-apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", system-ui, sans-serif`，`15.5px / 400`，无单位行高 `1.72`，单列限宽 `68ch`，不加粗正文；中文与数字单位（如 `160 ms`、`-18 dB`）使用不换行语义，防止孤字断行。
- **时间锚点、遥测数值与工具参数（等宽栈）**：`ui-monospace, "SF Mono", "Cascadia Mono", "Roboto Mono", Menlo, Consolas, monospace`，`12px / 500`，强制 `font-variant-numeric: tabular-nums` 消除 6.25 Hz 刷新时的水平抖动。

## Component Stylings

### Signature Move：48 槽静态内联 SVG 双轨相向时间纸带（Duplex Slice Ribbon）
- 通栏高度 `40px`（桌面）/ `28px`（移动），预分配 **48 个静态 SVG 槽位**（覆盖最近 `48 × 160 ms = 7.68 s` 声学历史），中轴 1 px 基准线分隔上轨（用户上行 dB 与 `p_spk` 语音活跃）与下轨（助手 TTS 播报与 `Soft-Duck -18 dB` 琥珀斜纹压扁段）。
- 触发 `flush_playback` 时在对应槽位点亮贯穿上下轨的朱砂红竖切线；最右端附 `160 ms` 实时帧预算柱；右侧独立展示 `−18 dB 避让` 与 `回声抑制` 两个离散微标（严禁合并）。
- **零 Metal 争抢实现**：每 160 ms 遥测到达仅原地改写 48 个预分配 `<rect>`/`<line>` 属性，空闲态严格 0 Hz，零节点增删、零 `rAF`。

### 按钮与主控语法
- 统一小圆角 `6px`（状态药丸 `999px`），按下 `90ms` 微缩 `scale(0.98)`，禁用态 `opacity: 0.48`。
- 唯一主动作「开始全双工通话」为松绿实底，通话中切为朱砂红「结束全双工通话」；次级动作「静音麦克风」为暖白底 1 px 描边，静音激活时切换清晰琥珀描边与状态标。

### 无框连续对话流
- 去除左右气泡与阴影卡；每条回合由「单行等宽时间与来源元信息 + 15.5px 中文正文」组成，仅用 2 px 左侧细标区分角色与来源。
- 正在被 `Soft-Duck` 避让的当前助手句轻降不透明度至 `0.72` 并挂行内 `−18 dB 避让` 标；被硬打断的句尾原地印入朱砂色 `— 已被打断 · flush`；`BACKCHANNEL` 降级为单行轻灰附和注记。
- 支持按 `turn_id` 原位异步回填 `user_transcript`（含 `已打断` / `已跳过` 标记）。

### 固定签批栏、非模态告警条与原生 `<dialog>` 抽屉
- **高危 `Side-effect gate`**：桌面置顶固定在右栏顶部；移动端浮于底部 68 px 拇指坞正上方（支持多条排队计数 `待确认 1/2` 与点击展开完整 `summary`）；**即使打开诊断 `<dialog>`，顶部仍镜像挂载同一实时审批条，确保高危确认永不被遮挡**。
- **非模态异常/抢占横幅**：固定挂载于双轨纸带正下方，处理麦克风权限拒绝、WS 自动重连（1s/2s/4s 倒计时）、`superseded` 多端接管与预算超限告警，保留对话上下文不清空。
- **诊断与任务 `<dialog>`**：使用原生 `<dialog closedby="any">` + `showModal()`（附 Safari 点击背景回退）、`dialog:modal` 与 `dialog::backdrop` `overscroll-behavior: contain` 滚锁、`@starting-style` + `transition-behavior: allow-discrete` + `overlay` 进出场（附 Firefox/Safari `data-closing` 回退），关闭后焦点精确归还触发按钮；**抽屉闭合时跳过内部高频文本 DOM 写入**。

### 动效曲线与减弱动态偏好
- 统一 1 套指数减速进场 `--ease-in: cubic-bezier(0.22, 1, 0.36, 1)`（`220–300ms`）与 1 套加速退场 `--ease-out: cubic-bezier(0.55, 0, 1, 0.45)`（`140–180ms`），拟声「唰—停」广电提词纸带步进。
- 空间位移动画仅声明在 `@media (prefers-reduced-motion: no-preference)` 中；`@media (prefers-reduced-motion: reduce)` 下剥离位移与缩放（使用 `transform: none` 而非 `scale: 1`），保留 `120–160ms` 柔和 `opacity` 淡入淡出。

## Layout Principles

- **全屏锁定工作区**：桌面采用 `100dvb` 视口网格，左对话区与右治理栏拥有各自独立滚动宿主，零整页双滚动条、零横向溢出（`scrollWidth === clientWidth`）。
- **核心断点**：
  - **桌面宽屏（`>1024px`，基线 `1440×900`）**：`48px` 顶播控栏 + `40px` 双轨纸带 + 非模态告警槽 + `minmax(0, 1fr) clamp(300px, 28%, 380px)` 左右双栏（1 px 炭墨竖线分隔）。
  - **窄桌面半屏（`769px–1024px`，如 `960×900` 并排 IDE）**：右栏自动折叠，通过顶栏任务入口唤起 `<dialog>`，高危审批自动转为底部非模态横条，保证对话阅读区宽度充裕。
  - **移动端（`≤768px`，基线 `390×844`）**：`44px` 顶状态栏 + `28px` 压缩双轨纸带 → **`y≈72px` 首屏直接露出实时对话流** → 按需浮起的非模态高危审批条 → `68px + safe-area` 固定底部拇指坞（主通话键 + 静音 + 任务账本入口）。
- **浏览器原生面一致性**：在 `:root` 声明 `color-scheme: light dark`、`accent-color`、`scrollbar-color`（保留 `scrollbar-width: auto` 与 `@supports not (scrollbar-color: auto)` WebKit 兜底，绝不过渡 `scrollbar-color`）与 `::selection` 暖松绿选中色。

## Generation & Iteration Notes

- **单文件宿主约束**：`crates/lfm3-duplex/src/p1a_ui.html` 经 `include_str!` 编译进二进制，任何后续迭代必须保持零外链、零构建步骤、零第三方运行时依赖。
- **Rust 契约与音频内核不可破坏**：修改 UI 时必须保持 `crates/lfm3-duplex/src/p1a_protocol.rs` 与 `p1a_server.rs` 全部单测断言（含 `MAX_IN_FLIGHT_CHUNKS = 12`、45 ms 半余弦 `flushImmediate` 与 `freshGain`、40 ms `prepareFillerToReplyTransition`、`#stat-dropped`、`#drop-badge`、`clearTaskCards()` 及全部协议分支/中文标签）。
- **诚实观测边界**：`TimrMetricsProjection` 4 桶指标（`routing_and_tier0` / `tier1_foreground` / `tier2a_builtin` / `tier2b_acp_and_gate`）在后端未暴露于 `/api/health` 前仅保留诚实只读预留槽，禁止前端伪造模拟数字。
- **真机与多状态验收**：改动 `p1a_ui.html` 后须过内联 JS 语法校验、Rust 全量测试与 `clippy`、桌面（1440×900 亮/暗 + 960×900）及移动（390×844）多状态实拍验收。
