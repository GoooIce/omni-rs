# Omni inference

Speech recognition, translation, speech synthesis and image generation run locally from a model checkpoint.

## Language

**Checkpoint**:
The model configuration, tokenizer and named learned tensors that together describe a trained model.

**Checkpoint layout**:
The expected names, dimensions and loading stages of the tensors in a checkpoint.

**Loop adapter**:
A zero-initialized set of external weights attached to a frozen language backbone to repeat a middle block of layers across multiple passes while preserving identical single-pass behavior to the unmodified checkpoint.
_Avoid_: looped checkpoint, loop weights, LoRA checkpoint

**Recurrent core**:
The contiguous middle span of transformer or hybrid layers executed repeatedly across loop passes between a single-pass prelude and a single-pass coda.
_Avoid_: inner loop, repeated middle

**Loop pass**:
One traversal of the recurrent core for the current input tokens, paired with its own isolated attention and convolution history so earlier passes are never overwritten.
_Avoid_: iteration, loop step, recurrence tick

**Workspace entry**:
The anchor-grounded mixing boundary applied before each pass after the first, combining the prelude output with the previous pass output so zero gates reproduce single-pass behavior exactly.
_Avoid_: loop projection, state reset

**LoopCD-Hidden**:
An inference-time hidden-state extrapolation applied between the final loop pass and the coda along the difference between the last pass and an earlier reference pass, rescaled to preserve hidden-state norm.
_Avoid_: contrastive logits, hidden steering

**Anchor-only ablation**:
An evaluation mode that zeroes all state read from previous loop passes while keeping adapter projections active, separating true recurrent-depth gains from extra LoRA parameter capacity.
_Avoid_: adapter ablation, zero-loop test

**Memory-over-loop attention (MoLA)**:
An encoder global-attention layer (`L2`, `L6`, `L10` in `U-LFM3-Omni`) that on feedback traversals (`r >= 2` and single-traversal `MoL` / `MoL-Hybrid` decoding) replaces prefix sequence keys and values (`j < t`) with memory keys and values projected from the normalized cut-plane representation `z_(<t)` and concatenates them with current-loop local depth keys and values at `j = t` inside one unified Softmax without a loop gate (`mola_mode = "unified"`). A legacy dual-softmax gated mode (`mola_mode = "legacy_gated"`) is retained only for historical v1–v3 checkpoints.
_Avoid_: dual-softmax gated memory, cross-pass KV merge, loop self-attention

**MoL-Hybrid decoding**:
An inference schedule for `U-LFM3-Omni` (`mol_hybrid_1` or `mol_hybrid_2`) that runs `k in {1, 2}` parallel encoder loop passes on the prompt, freezes Loop-`k` local `ShortConv` and sliding-window states while projecting prompt memory keys and values from `z^(k)_(<P)`, and executes one recursive feedback traversal `F_t` (`MoLA` active) per generated token at `1x` decode cost and `12 KiB/tok` FP16 global KV (`3` encoder memory-KV layers + `3` decoder cross-KV layers). Setting `R = 1` with `mola_layers = ()` disables loop feedback and yields a non-looped 12/12 causal encoder-decoder (`CED-Hybrid`) rather than looped `U-MoLT`.
_Avoid_: prompt-only loop with MoLA-off decode, multi-pass KV cache

**Cross-global decoder layer**:
A non-recurrent decoder global-attention layer (`L14`, `L18`, `L22` in `U-LFM3-Omni`) whose queries come from the decoder stream while its keys and values are projected from the encoder cut-plane representation `z^R`, optionally annealed from stock self-attention via `alpha in [0, 1]`.
_Avoid_: decoder self-attention, encoder residual skip

**Decoder tail window**:
The exact bounded local receptive field of the `U-LFM3-Omni` decoder (`6 * 6 + 3 * 255 = 801` past positions / 802 tokens in hybrid mode, or `6 * 6 = 36` past positions / 37 tokens in strict-cross mode), allowing long-context prefill and chunked streaming to skip earlier decoder positions without numerical error on the active suffix.
_Avoid_: approximate prefix drop, sliding-window truncation

**KV cache**:
Attention keys and values retained for already processed positions in one decoding history. Reusing a prefix is valid only while the corresponding history remains unchanged.

**Session**:
One stream of speech recognition with its own audio history and decoding state. Sessions share a model but never share their evolving transcript.

**Omni conversation**:
An ordered exchange in which a user turn can combine text, images, video and audio, and an assistant turn contains text, speech, or interleaved text and speech. Video frames and their soundtrack retain their relative timing.
_Avoid_: transcription session

**Speculative cycle**:
One DSpark round: propose (draft block from the markov head), verify (one target forward over the block), accept (longest prefix matching the target's greedy argmax, plus one correction token), retain (KV rollback to the accepted prefix). The draft block length adapts over the ladder 3/8/16 by measured acceptance.

**τ (acceptance length)**:
Accepted draft tokens per verify cycle (`draft_tokens_accepted / cycles`). Content-dependent — ~2 on hard-to-predict prose, ~7.7 on repetitive code for the 35B int4 model — and the dominant lever for tokens per second once verify sits at its bandwidth floor.

**Calibrated verify size**:
The chain length or best-first live-row count chosen by the ledger's rule `E(n) − rate · cost[n]` from measured per-depth acceptance and verify-phase host wall clock. Bounded to `[3, 8, 16]` for chains and `[2, 6, 14]` for best-first trees so each verify shape stays autotuned; active only when `MINICPM_DSPARK_LEDGER=1`.

**Conversation checkpoint**:
A self-contained snapshot of one conversation slot's KV and linear state together with its KV-aligned token history, stored at a turn boundary and at prefill end. A later request restores the deepest checkpoint that is a strict prefix of its prompt and prefills only the suffix.
_Avoid_: shallow KV clone, prefix rewind, prefix truncate

**State cache namespace**:
The hash that scopes persisted conversation checkpoints to the weights that produced them: model file names, sizes and modification times plus the config hash, the optional drafter directory, the state-layout version and the block row count. Entries from another namespace are ignored.

**Confidence prefix**:
The ancestor-closed set of candidate-tree nodes selected by best-first expansion, each scored by the summed log-softmax transition score along its root path. Choosing its size is choosing the verify prefix; there is no separate confidence threshold.

**Transcription**:
A complete speech-recognition run from incoming audio to committed text, including how input ends and the run's timing statistics.

**Committed text**:
Transcript text that will not be revised by later audio. Concatenating the emitted deltas reproduces this text.
_Avoid_: partial hypothesis, tentative text

**Normal end**:
The end of an audio source, after which remaining audio and the final decoding budget are processed.

**Interruption**:
A request to stop decoding and retain committed text, discarding audio that has not yet been processed.
_Avoid_: normal end, pause

**Learning utterance**:
A completed user-provided speech segment considered for local speech training. It is not verified training data until its audio and provenance have passed admission.
_Avoid_: transcription, ground truth

**Real-time factor (RTF)**:
Time spent in decoding divided by the duration of audio represented in the transcript events. Model loading and waiting for audio are excluded.

**Translation**:
One text-to-text generation from an immutable source-text snapshot and a target language. The translated text is separate from the source; using it as speech-synthesis input is an explicit action.

**Radix prefix cache**:
The index of completed translation token prefixes for one loaded model. Each indexed span records the KV pages that hold it, not a separate copy of the dense attention tensors. A later translation reuses the longest matching prefix and locks it until that translation finishes. Eviction drops only an unlocked leaf, and it never recycles a KV page that a translation still holds. Audio and image embeddings cannot be identified by text tokens alone, so they are never indexed here.
_Avoid_: dense KV trie

**KV page**:
A fixed-size group of attention-history positions whose physical location is independent of its logical position in a translation. Shared prefix pages remain unchanged until every translation using them has finished or acquired its own writable copy.

**Continuous translation batch**:
A changing set of translations that compute their next prompt or output tokens together while retaining independent histories, sampling and cancellation. New translations can join between computation steps, and completed translations release their place immediately.

**Decode history**:
The private attention state for an autoregressive sequence. A translation's decode history is the KV pages that translation currently holds. Sharing those pages with later translations is the radix prefix cache, not the decode history. Speech recognition can rewind its uncommitted suffix; speech synthesis extends its backbone history frame by frame. Metal page storage is optional and does not imply cross-request prefix reuse.

**Continuous transcription batch**:
Offline audio sources sharing text-decoder steps while retaining independent resampling, audio encoding, committed transcripts and termination. A live source that blocks waiting for microphone input cannot join this executor.

**Continuous synthesis batch**:
Speech requests sharing semantic-head and depth-decoder work at a codec-frame boundary. Each request owns its backbone history, sampler, audio codec and output. Finishing one voice does not reset another voice's state.

**Speech script**:
The complete text a speaker submits for synthesis in one action, spoken in order as one or more speech texts.
_Avoid_: speech text, long text, passage, prompt

**Speech text**:
The words one speech synthesis is asked to speak, including official inline vocal events.
_Avoid_: voice instruction, enhancer prompt, prompt, speech script

**Voice instruction**:
Optional natural-language direction for how a speech synthesis should sound, in the same language as the speech text. Empty means that synthesis has no voice instruction.
_Avoid_: speech text, reference transcript, enhancer prompt, prompt

**Reference transcript**:
The words actually spoken in a reference recording. It stays paired with that recording.
_Avoid_: speech text, voice instruction

**Voice-conditioning**:
The optional voice instruction and optional reference recording, with its reference transcript. It is fixed for one speech synthesis, and every speech synthesis of one speech script shares the same one.
_Avoid_: speech text, enhancer prompt

**Voice anchor**:
The one reference recording and reference transcript that every speech synthesis of a speech script shares. It is the recording the speaker supplied, or the opening of the script's own audio when none was.
_Avoid_: per-speech-text reference, anchor segment, voice drift

**Enhancer prompt**:
The standing instructions for rewriting a speech text and a voice instruction. It is neither the speech text nor the voice instruction.
_Avoid_: speech text, voice instruction, prompt

**Speech synthesis**:
One generation of speech from a speech text and voice-conditioning snapshot, including its independent sampling, generated frames and delivered audio. A single request and a continuous synthesis batch stop at the same frame ceiling: pending audio is delivered, and the backbone is not continued past that frame. An interruption retains audio already delivered and discards audio that has not been delivered.

**First audio latency**:
Time from the start of speech synthesis to the beginning of its first successful audio handoff. It excludes the recipient's processing time and any delay before physical playback.

**Diffusion trajectory**:
One image request's evolving latent, timestep, conditioning and optional negative-guidance branch. Several trajectories can share DiT projections and MLPs even when their dimensions or timesteps differ; their attention histories remain separate.

**Inference job**:
One admitted HTTP request with its own progress, result and cancellation handle. Execution returns the result value and any files still to be written; it does not mark the job terminal. The terminal state is published once, after execution releases request resources and any result file is published. A cancellation can retain completed partial output; an execution or publication failure remains an error.

**Published result**:
A completed audio or image file whose download link remains valid while the file is retained, independently of inference-job history and application restarts. For a cancelled speech inference job, a published result requires at least one handed-off audio sample and contains every sample handed off before the interruption.

## 执行位置

**Compute backend**:
The portable Burn execution target (`wgpu` or `cpu`) that runs model graphs without platform-specific hardware calls.
_Avoid_: platform backend, Metal-only backend

**Apple accelerator layer**:
Optional Apple Silicon acceleration (Metal MSL passthrough and Neural Accelerator TensorOps) layered alongside the compute backend behind explicit features and fallback guards.
_Avoid_: default backend, mandatory Metal

**Neural Accelerator**:
GPU 每个着色器核心里的矩阵单元，经 Metal 张量运算使用。
_Avoid_: Apple Neural Engine, ANE, NAX

**Apple Neural Engine**:
独立的神经引擎；历史实验性 ANE 后端曾走该硬件，现已按 ADR-0013 退场，不再与 GPU 内的 Neural Accelerator 混称。
_Avoid_: Neural Accelerator, NAX

## 模型获取与外部提供方

**Download route**:
The configured checkpoint acquisition strategy—automatic best-source selection per checkpoint with the target host disclosed before transfer, or a pinned source preset (ModelScope, Hugging Face, or a custom mirror endpoint)—plus optional HTTP(S) proxy.
_Avoid_: mirror URL, source flag

**Checkpoint bundle**:
A named task-oriented group of checkpoints acquired together as one unit, such as the weights required for music generation.
_Avoid_: multi-model pack, weight zip

**Capability slot**:
An independently switchable task boundary in the desktop workflow—prompt enhancement, speech recognition, speech synthesis, or translation—whose provider selection never silently alters another slot or crosses the local/external boundary. Prompt enhancement activates locally only when a compatible local text encoder is present on disk, or via an explicitly configured external provider.
_Avoid_: global provider, model mode

**Capability provider**:
Either a local model available for a capability slot or an explicitly selected OpenAI-compatible external endpoint bound to that slot.
_Avoid_: cloud fallback, remote engine

**Residency budget**:
The share of host memory allocated to keeping idle checkpoints loaded across modalities; when a new modality exceeds it, idle checkpoints are unloaded least-recently-used first.
_Avoid_: infinite cache, VRAM leak

## 自改进与模型定制

**Self-improvement loop**:
An iterative cycle that diagnoses model failures, gathers verified examples, and promotes a candidate only after it passes independent quality and retention gates, regardless of how weights are updated.
_Avoid_: unqualified RSI, online training

**Teacher harness**:
An inference-time condition—such as an explicit instruction, deterministic execution record, or privileged context produced by an external auxiliary model—applied to the same frozen base model to elicit reference behavior stronger than the unassisted student without mixing hidden states across models.
_Avoid_: prompt hack, synthetic oracle, cross-model distillation

**Verified gap**:
A diagnosed failure on which the unassisted student fails an independent verifier while the same base model with a teacher harness passes that verifier, forming the sole positive difference signal admitted to harness internalization.
_Avoid_: raw weakness sample, unverified failure

**Quarantined weakness**:
A diagnosed weakness family on which even the base model with its teacher harness fails independent verification or statistical precheck, withheld from closed-form weight updates to prevent regression.
_Avoid_: hard training sample, retry failure

**Controlled self-replay**:
Model-generated output (such as speech) that has passed an independent external verifier and deterministic checks before re-entering the opposite-modality understanding pool, kept strictly separate from external holdout evaluation.
_Avoid_: self-scoring, pseudo-label loop

**Script-mediated visual loop**:
A self-improvement loop for a model without pixel image generation in which text output authors a deterministic scene script (such as Forma or Three.js), a trusted renderer produces images and exact scene truth, and visual input is evaluated against that truth.
_Avoid_: image diffusion loop, chart hack

**Modality counterfactual**:
A deterministic minimal perturbation applied to a verified sample—such as audio silence substitution or content swap for speech, or single-attribute script perturbation and camera rotation for rendered scenes—whose ground-truth answer changes predictably to confirm genuine input grounding.
_Avoid_: data augmentation, random noise perturbation

**Harness internalization**:
A training-free adaptation method (BaseRSI) that captures activation gaps between a validated teacher harness and the unassisted student and encodes them into model weights or side branches without gradient updates.
_Avoid_: RSI, LoRA fine-tuning

**In-place neuron rewrite**:
A zero-overhead checkpoint edit produced by harness internalization that replaces dormant neurons directly inside standard model weights so inference runs unchanged.
_Avoid_: weight patching, full fine-tuning

**Residual key bank**:
A switchable side-branch artifact (`ReKeyBank`, `rekey-lfm3-v1`) produced by harness internalization and attached per unrolled backbone step after post-FFN normalization when layers cannot absorb the edit directly into base weights; composes with a loop adapter and is mutually exclusive with a speech adapter.
_Avoid_: LoRA adapter, loop adapter

**View edit**:
A zero-backprop vision checkpoint and runtime edit (`view-edit-lfm3-v1`) that resamples the spatial patchifier linear kernel via flat-patch-preserving box aggregation while scaling image and video processor pixel bounds in lockstep.
_Avoid_: vision LoRA, image super-resolution

**Rollout capture gateway**:
An ephemeral loopback OpenAI-compatible HTTP proxy paired with a single-owner model queue and an inflight drain barrier that intercepts multi-turn external agent calls, records exact prompt and response token IDs with top-K log-probability support, and projects verified trajectories into shared-suffix turn policies or collapsed single-turn code traces.
_Avoid_: remote API server, background daemon

**Finale cost frontier**:
The deployment-time inference budget per request—measured in generated text tokens, synthesized speech frames, and encoded vision patch tokens—enforced independently of one-time outer proposer development budget so candidate promotion never trades runaway runtime cost for score gains.
_Avoid_: training budget, raw score threshold

**Inputs fingerprint**:
The canonical cryptographic digest binding an evolution ledger and exported edit receipt to the exact base checkpoint files, active loop adapter, dataset split manifest, and closed-form solver hyperparameters that produced them.
_Avoid_: build lock, git commit pin

**Speech adapter**:
The legacy gradient-trained adapter for on-device Chinese speech adaptation, distinct from a loop adapter and frozen against new task work.
_Avoid_: loop adapter, voice checkpoint

## 全双工实时交互

**Duplex session**:
A continuous full-duplex exchange between a user and a front model sliced into fixed-duration time intervals, where incoming speech, user text, and external results interleave with outgoing speech, synchronized text, and background work without turn locks.
_Avoid_: live turn, half-duplex chat, transcription session

**Duplex chunk**:
One fixed-duration time slice of a duplex session consisting of an input slot (incoming user audio, optional user text, and arriving external payloads) followed by an output slot (model speech or silence, synchronized text, and control or background work).
_Avoid_: audio turn, frame batch, packet

**Front model**:
The local single-pass language-and-speech model that conducts real-time duplex chunks directly with the user, deciding moment by moment whether to speak, backchannel, stay silent, call tools, or delegate.
_Avoid_: loop front model, voice bot

**Backend delegation**:
Asynchronous handoff of heavy reasoning or multi-step work from the front model to a stronger backend model with shared conversation context while the front model continues real-time duplex interaction and weaves arriving results into later chunks.
_Avoid_: blocking fallback, synchronous escalation

**Progressive compaction**:
Folding raw turn audio into a token-budgeted recent text window immediately at each turn boundary while asynchronously rolling displaced older turns into a bounded **Session summary**, keeping a long **Duplex session** within real-time latency and memory budgets.
_Avoid_: hard window drop, raw audio retention window, raw audio pruning

**Source recording**:
An immutable imported audio asset representing one raw capture—dual-track, stereo split-channel, or mono—carrying a shared conversation cluster and speaker identity so slices taken from it never cross train, validation, and test splits.
_Avoid_: raw episode, training WAV, project audio

**Duplex clip**:
A bounded, reviewable time range sliced from or mapped one-to-one with a source recording that carries track spans, duplex events, optional compacted history, and review status before compilation into duplex chunks.
_Avoid_: raw recording, JSONL episode, audio turn

**Track span**:
A continuous labeled vocal interval on either the user track (directed speech or side-talk) or the assistant track (main reply or backchannel) of a duplex clip, pairing time bounds with its transcript and optional clean audio override.
_Avoid_: chunk run, VAD block, turn segment

**Duplex event**:
A timestamped interaction or control point on a duplex clip timeline—a barge-in cut-in and yield boundary, a background action trigger, an asynchronous external payload arrival, or an injected user or context text entry.
_Avoid_: family label, control token, timeline note

**Consensus transcript**:
由至少两个独立模型家族（或源语料人工真值与独立 ASR 家族）交叉一致确认的 **Track span** 文本；同家族输出不得互相背书，原始各家转写作为候选假设保留。
_Avoid_: ASR 结果, 自动转写

**Duplex context**:
从不可变 **Source recording** 或待审 **Duplex clip** 提取的只读双轨信号与证据快照，供外部调用方 Agent 离线判别。
_Avoid_: 提示词上下文, 切分输入

**Annotation plan**:
由外部调用方 Agent 基于 **Duplex context** 产出的结构化预标注提案，在通过确定性门禁与审校前不具备训练真值地位。
_Avoid_: 自动标注结果, AI 标注

**Admission overlay**:
附着在不可变标注证据之上的可重算训练准入层，仅记录经多重门禁、多模态复检与批次抽检解锁后可进入 `train` 的 **Duplex clip**，不得替代人工终审态。
_Avoid_: 自动已审校, 自动 reviewed

**Auxiliary audio pool**:
与真实分离双轨 **Source recording** 隔离的单声道与辅助声学素材池（按许可分档），仅用于房底噪增强、抗误触负样本或无串音程序化双轨合成。
_Avoid_: 外部全双工语料

**P1aContinuous**:
零控制符连续倾听全双工协议：在 **Duplex session** 倾听期仅向 **Front model** 主 **KV cache** 连续追加 160 ms 因果音频流（不插入回合分隔符），仅在真实开口、收尾或打断让话边界写入回合切换标记。
_Avoid_: 碎片交错协议, v6_onset_only, P1b

**DuplexListenGate**:
挂接在 **Front model** 倾听期隐藏态与 **CausalAcousticStateV2** 之上的轻量独立门控头，按 160 ms 切片解耦判定静听、**Side-chain backchannel** 或正式开口，不向主 **KV cache** 写入控制符。
_Avoid_: 静音分类器, lm_head 门控, VAD 开关

**BargeInGate**:
在 **Front model** 说话期并行监测用户后投影音频特征与 **CausalAcousticStateV2** 的轻量打断门控头，用于判定继续发声或立即让话并触发环形缓冲无损回放。
_Avoid_: 语音活动检测器, 能量打断阈值

**CausalAcousticStateV2**:
基于单块 160 ms 输入音频因果维护的 14 维声学状态向量，覆盖全频带语音活动、相对说话能量骤降与封顶轮次计数，为 **DuplexListenGate** 与 **BargeInGate** 提供与语速停顿对齐的声学信号。
_Avoid_: 离线 VAD, 原始能量特征

**Side-chain backchannel**:
在 **P1aContinuous** 倾听期命中短附和时经旁路播放极短应和音频而不闭合用户主 **KV cache** 连续音频流的机制，确保长叙事听觉上下文零断点。
_Avoid_: 主流插播附和, 回合内附和

**Static-merged V14c checkpoint**:
将解耦单轮中文字音适配（语言主干、音频投影与全解冻语音深度解码器）1:1 静态合并进标准原版权重、且丢弃全部训练期辅助头的单文件模型 **Checkpoint**，可在不修改底层推理核心的前提下直接加载运行。
_Avoid_: 运行时 LoRA 权重, 含 OPF 权重, 双工重训底座

**Foreground tool call**:
由 **Front model** 发起、绑定当前对话轮次 `turn_epoch` 的短时异步工具调用，用户硬打断换话题时立即作废并补写取消回执。
_Avoid_: sync tool, fast tool

**Pending announcement**:
已完成但暂未播报的 **Backend delegation** 结果，在 **Duplex session** 繁忙时排队，待空闲静默窗口自然切入播报。
_Avoid_: notification, push message

**Side-effect gate**:
工具执行器按只读与变更分级并在变更操作前要求单次显式确认的安全门禁。
_Avoid_: permission prompt, safety hook

**Session summary**:
由后台模型异步维护的单条有界文本记忆块，汇总在 **Progressive compaction** 中被挤出近期文本窗的旧对话，注入于近窗之前，并在未配置后台模型时平滑省略。
_Avoid_: long-term prompt, raw transcript dump

**Tool router**:
在本地直答、内置与 MCP 工具调用、**Model escalation** 与 **Backend delegation** 之间完成单次统一前置决策的轻量路由模型（同时保留 `post-arbitrate` 后置仲裁作为可选本地极速模式），避免将完整工具定义塞入前台 **KV cache**。
_Avoid_: keyword allowlist, prompt tool dump

**Model escalation**:
将超出本地 **Front model** 能力上限的难问题交由更强流式语言模型在前台接管回答，其分句直接经前台隔离纯语音通道实时合成并全程受打断管控，与异步 **Backend delegation** 严格区分。
_Avoid_: blocking fallback, synchronous delegation
