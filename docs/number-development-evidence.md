# 数字听答开发证据：当前边界与后续接线

当前评分接口接收调用方提供的逐题原文，按实际原音频、交换音频和静音条件重新计算结果；它不接受“正确”布尔值作为答案真值，也不因此证明这些输出来自真实模型。任何调用 `summarize` 或 mock 推理得到的报告都固定为 `insufficient_evidence`、`candidate_eligible=false`，不能构造保留集读取凭据。原文、输入身份和正常结束状态留在报告中供复算。

[独立 v3 数据入口和开发协议预注册](number-development-preregistration.md)提供输入隔离、目标语音码和显式训练路径。新增的 v3 本地比较可以执行真实开发推理，但尚不能完成正式验收；格式及 mock 测试不能作为联合训练质量的证据。

`number_audio preregister-v3 MODEL DATA STATE REGISTRATION` 在训练后检查 v3 检查点、实际模型与数据、当前评估程序和已有回归计划，再在新目录冻结协议及 `v3-evaluation-policy.json`。`number_audio dev-v3 MODEL DATA STATE REGISTRATION REPORT` 只接受该注册：重算身份并使用冻结的不同答案一对一交换，在底座和候选上各运行原音、交换音、等长静音；每次使用全新 cache，并保留逐题原文、实际音频 PCM 身份、臂、条件及终止原因。评估只向模型提供固定指令和 PCM。注册和报告均不可覆盖，过程持有前台、设备、父状态及实际检查点目录的训练租约。

发布前失败或取消不会发布完整报告；报告或注册策略文件成功发布后，若父目录同步失败，错误会明确提示文件已发布但持久化未确认。此时文件可能存在且不可直接用同一路径重试，操作者应检查原工件；程序不会自动删除或覆盖它。语音输出目录在生成前独占创建，失败或取消可能留下不完整目录，同样不会自动覆盖或删除。

显式本地权重验证可运行 `number_v3_train` 测试中被忽略的 `v3_real_registered_development_with_local_weights`，先设置 `LFM3_MODEL`、`LFM3_NUMBER_V3_DATA`、`LFM3_NUMBER_V3_STATE`，使用匹配源码训练出的检查点，并传 `-- --ignored --exact`。探索数据的假盲承诺只能用于烟雾检查；该测试的成功不表示来源、回归或模型质量已验收。

冻结文本解码策略记录由实际模型配置和生成配置解析的停止/抑制 token、上下文长度、后端，以及 FP32、贪心、32 token 和 16 kHz；真实文本生成直接使用生成该记录的同一组选项。评估前后重验模型、候选、数据、二进制、策略和注册；加载到内存的检查点也按保存使用的规范 JSON 重算身份。配置和代码身份约束遵守流程的本机运行，不能作为操作系统对进程映像或真实来源的认证。

提供 `--r2t2-model MODEL --r2t2-binary BINARY` 时，注册和运行均可显式选择 `--r2t2-mode cpu-f32` 或 `metal-f16`；省略模式保留 Metal/F16 默认。注册后 `dev-v3` 必须使用同一模式、同一工具身份，并额外指定尚不存在的 `--voice-dir DIRECTORY`。两个模式均由 v3 执行器显式传入全部已冻结的 R2T2 选项，包括布尔值；CPU/F32 的中间 token 上限为 32，Metal/F16 为 4，最终上限均为 128。任一转写事件报告截断、取消或缺少状态均失败关闭。所选 R2T2 二进制须支持 `--json=true`、`--realtime=false`、`--warmup=false` 和 `--no-cache=false`，旧二进制若不接受这些参数会报错，需选择支持这些参数的新构建并重新注册。R2T2 原有不带值的布尔开关仍可使用；只有 `--warmup=true` 才要求 `--audio`。v3 不修改独立自朗读的执行器或检查点协议。语音生成的停止条件、采样参数、codec 格式和 R2T2 参数均冻结并重验。未配置 R2T2 时输出语音明确为 `not_run`；`--breeze-model`/`--breeze-binary` 只绑定身份，五类回归也只冻结输入，均未执行。

例如，在操作者已准备好本地模型、匹配的训练状态和隔离数据后，可用同一构建程序显式注册和比较（`REGISTRATION`、`REPORT`、`VOICE_DIR` 均须是新路径）：

```sh
cargo run --offline --locked --manifest-path crates/omni-rsi/Cargo.toml --no-default-features --features native,cpu --example number_audio -- \
  preregister-v3 "$MODEL" "$DATA" "$STATE" "$REGISTRATION" \
  --r2t2-model "$R2T2_MODEL" --r2t2-binary "$R2T2_BINARY" --r2t2-mode cpu-f32
cargo run --offline --locked --manifest-path crates/omni-rsi/Cargo.toml --no-default-features --features native,cpu --example number_audio -- \
  dev-v3 "$MODEL" "$DATA" "$STATE" "$REGISTRATION" "$REPORT" \
  --r2t2-model "$R2T2_MODEL" --r2t2-binary "$R2T2_BINARY" --r2t2-mode cpu-f32 --voice-dir "$VOICE_DIR"
```

语音目录保存每个条件/臂的原始 tokens、codec 帧和 24 kHz float WAV，报告记录相对于 `--voice-dir` 的文件名、SHA-256、生成结束原因、有效性、转写原文与按实际输入答案计算的逐题 CER；应同时保留报告和完整语音目录以便复核。按臂和条件统计的 `mean_case_cer` 是已有逐题 CER 的算术平均，并记录可计算题数。有效性只检查帧形状、码值、结束标记位置及有限非零 PCM，不证明可懂度或语音质量；正常结束还要求已登记的文本停止 token 和最终全码本 EOS。有效但异常结束的语音可以计算转写 CER，数字正确标志仍为假；不能仅凭 CER 判断通过。无效音频不运行 ASR，CER 为 `null`；全部或部分无效时分别标记 ASR 未运行或部分运行。静音没有规则答案，CER 为 `null`。CER 沿用既有字符口径，数字同值另用现有数字评分判断。R2T2 返回空语种时保留空原文并标记 `unknown`，不据此推断中文。即使没有截断标记，ASR 仍可能漏词；生成语音的独立人工听审仍未完成，工具转写不是人工真值。

语音比较预先限制最多 6,000 条条件观察（即 1,000 个完整开发题）、每条最多 180 个生成 slot 和 30 秒输出、总输出不超过 1,200 秒；生成期间逐 PCM 事件检查当前条目和累计余额，超限立即停止并拒绝报告，不抽样截断。生成器在回调前已分配并追加当前事件，因此最多可能暂时多持有一个越限事件的 PCM。CPU/F32 R2T2 每条通过独立本地进程调用，单次超时为 1,200 秒；Metal/F16 为 300 秒，均写入注册策略并支持取消。11.52 秒语音的单条 CPU 诊断曾花约 329 秒，说明原 300 秒不够；新上限仍不能保证所有输入完成，诊断不回填原先失败的比较。标准输出/错误在进程退出后检查 4 MiB 上限，运行期间的临时文件增长不能视作严格磁盘配额。模型和工具目录仍须由操作者保持可信、稳定并与保留秘密隔离。

报告中的数字评分复用已有中文/阿拉伯数字和静音字面规则，成对统计复用 `number_gate`；其来源独立性仍只是分组声明。`silence_numeric_rate` 是输出中出现数字字面的比例，不等同于幻觉率，例如“请再说一遍”也可能被计入。当前真实或注入执行均固定为 `insufficient_evidence`、`candidate_eligible=false`，不构造保留集凭据、不读取保留秘密或发布候选。注入回调标记为 `injected_unverified`，不能作为真实执行或质量证据。

## 保存的开发语音工件复核

`number_v3_voice_recheck::recheck_registered_voice_file` 接受已由 `verify_registration` 重验的开发注册、注册目录、保存的比较报告和显式开发语音目录；其返回值是只读诊断，不写文件。它重新检查注册协议摘要、报告的候选/底座/完整 codec/评估器身份、v3 策略与报告参数，以及每个开发题两臂的原音、冻结换音和静音观察。它有界读取每条保存的 frames JSON 和 WAV，检查文件哈希、帧形状及码值、24 kHz 单声道 float32 样本、相对所给策略的停止 token 和 EOS，并用保存的转写及实际换入音频的规则答案重算逐题 CER、数字判断和各臂/条件汇总。无音频、无效帧和异常结束的记录保留在结果中；缺失、重复、冲突、可检测的篡改、超过预算或取消均返回错误，不对剩余条目冒充完整结果。另有接收已解析 `Value` 的 `recheck_registered_voice`；若来源是文件，应使用文件入口以拒绝重复 JSON 字段。

显式本地入口可将诊断打印到标准输出；调用方须提供注册时使用的原评估器文件、候选文件、模型、开发数据和 R2T2 身份文件，若注册还绑定 Breeze 则在末尾追加其模型和二进制路径。入口逐级打开并固定注册目录，然后重新读取和比较协议、实际开发清单与音频、公开保留元数据、回归输入清单、模型、完整 codec、候选、评估器和工具身份，不读取训练清单、训练音频或训练目标。它使用专门的受限开发视图，不构造或返回 `RegisteredDevelopment` 或 `VerifiedDevelopment`；输出明确标记 `training_identity=not_reverified`、`partition_isolation=not_reverified`、`protocol_authenticity=not_verified`。所给协议和对应本地文件的摘要一致，不证明协议确曾冻结、训练数据未改变、跨分区真实隔离或来源许可；这些仍需独立的完整注册核验与人工证据。模型和工具文件只用于身份核对，不启动模型、codec 或 ASR。`DATA` 必须是已授权的开发数据目录，`VOICE_DIR` 必须是开发语音工件目录，不能指向私有保留材料；入口无法自行识别用户指定目录的真实用途。在这些路径选择前提下，它不打开私有保留题、盐或媒体。

```sh
CARGO_TARGET_DIR="$PWD/target" CARGO_BUILD_JOBS=1 \
  cargo run --offline --locked --manifest-path crates/omni-rsi/Cargo.toml --no-default-features --features native,cpu \
  --example number_voice_recheck -- "$MODEL" "$DATA" "$CANDIDATE" "$EVALUATOR" \
  "$REGISTRATION" "$REPORT" "$VOICE_DIR" "$BACKEND" "$R2T2_MODEL" "$R2T2_BINARY"
```

注册、报告与语音目录的路径逐级拒绝符号链接和 `..`，文件拒绝符号链接与硬链接；中文目录可用。macOS 上若路径经过 `/var` 或 `/tmp` 等系统别名，请先使用物理路径。报告最多 64 MiB、750,000 个 JSON 节点和 6,000 条观察，协议最多 32 MiB、1,000,000 个节点，单个 frames 文件最多 2 MiB、30,000 个节点，语音工件读取合计最多 256 MiB；节点预算在解析期间执行，包含对象键。同时执行冻结策略及单条 30 秒、合计 1,200 秒等上限；预算可能保守地拒绝更大的既有工件。正常停止声明必须与保存的最后一个 token 一致，仍不证明真实生成。结果对应本次实际读取的字节；不证明文件在之后保持不变，也不抵御同一账户的主动篡改。

CLI 使用受监督的本地子进程完成身份核验和复核，Ctrl-C 会中止该进程组，核验完成前不会向标准输出发布结果；`native` 特性为该复核和取消路径所必需。结果输出也由独立进程监督：接收方不读取时可以取消，输出阶段在 30 秒后触发超时和进程终止；管道关闭、超时或取消均以非零状态退出，终止后还需等待操作系统回收进程。标准输出可能已经包含部分或全部结果，不能撤回，调用方应检查退出状态及完整 JSON。Unix 错误提示限于 4,096 字节，通过父子专用 socket 传递给单独受监督的短超时写入进程，不依赖临时目录，不把错误文本放进进程参数，也不修改继承的 stderr 描述符状态。stderr 被堵塞或关闭、socket 无法分配或子进程无法启动时，提示可能截断或缺失，退出状态仍为非零。Unix 的 CPU-only 构建不能执行复核，也使用该有界路径报告缺少 `native`；非 Unix 的受监督输出不受支持。库的同步 `VoiceRecheckRegistration::verify_and_recheck` 对沿用的旧身份哈希本身不提供分块取消保证；需要此保证的调用方应采用受监督进程。开发清单和公开保留元数据沿用原有解析路径，上述报告、协议和帧文件的节点预算与解析期取消不能外推到它们。外部强制杀死监督进程时，操作系统可能留下工作进程，调用方须自行确认其退出。

身份哈希的字节协议与 #79 的 `speech_asr.rs`、`speech_checkpoint.rs` 保持原样；复核路径改动了计入 v3 身份的 `number_development.rs`，也改动了 v3 策略绑定的 `number_v3_evaluation.rs`。因此旧 v3 注册、策略或训练检查点在当前源码下可能因源码身份变化被拒绝；旧检查点须原样保留，不能自动迁移、覆盖，也不能声称可恢复。新的工作须在最终集成基线上重新生成和核验相关身份，不能把本次合成测试视为迁移证明。

语音策略文件独立于通用注册协议，其来源真实性未被该注册对象认证；同时更改策略和报告时，本入口无法确认原冻结策略，因此结果明确标记 `policy_authenticity=cannot_recompute`、`termination_verified=false`，逐条正常结束和相关统计仅相对于所给策略。一致性检查、文件哈希和保存的转写不证明实际执行或人工听审。复核不重跑 codec，不能证明帧与 WAV 的因果对应，也不验证来源许可、回归或模型改善；报告中的训练数据摘要、训练实现摘要、旧 codec 权重摘要和更新次数列为未复算。结果始终为 `insufficient_evidence`、`candidate_eligible=false`，不能构造 `VerifiedDevelopment`、读取保留集或晋级。并行身份和门控修复合并后，须在最终基线上重新验证注册与本入口。

## 开发文本观察的复算预检

`recheck_registered_observations` 接受已注册的 train/dev 快照和一份不可信报告，核对协议身份，并要求每个开发案例恰有两臂各三条原音、冻结交换和等长静音观察。它依据注册中的实际 PCM 重算输入哈希与样本数，按换入音频的规则答案及完整静音原文重新计算文本结果、正常结束计数和成对统计；缺失、重复、换音频、PCM 不符、逐题分数或汇总不一致会拒绝。数值门槛只按声明的来源 ID 与报告的结束事件计算：30 个不同 ID、至少 5 个百分点及预注册的 95% 区间下界；不同 ID 不能证明真实说话人或来源独立。

复算从逐题观察和整数计数独立计算派生汇总；派生浮点只接受本次计算值，或该值经当前 `serde_json` 一次序列化和解析后的精确值，以兼容合法报告的落盘往返，不使用宽泛误差范围。整数、阈值和其他字段仍严格检查。取消在统计前后及返回前检查；单次统计计算内部不保证即时中止。

通用预检不持有 v3 生成策略，`termination_token_policy=not_checked`；它只能识别停止事件的结构，不能确认 token 合法，文本结束计数及其数值门槛只是暂定值。受控 v3 路径在输出报告前，使用重新核对过的冻结策略验证每个文本停止 token，并写入 `observation_recheck`；`matched_registered_tokens` 只表示 token 与这份策略匹配，不证明真实模型执行。它单独比较原音、交换和静音的文本正常结束计数，不把语音结束冒充文本结束或反之。

此复算尚不验证语音帧、WAV、R2T2 转写/CER 或语音听审，不执行或重验五类回归，也不核实授权、人工参考或来源声明。报告中的执行字符串、自报通过、内容哈希和不同 ID 都不能代替这些证明；无论输入是真实路径报告还是注入/mock 结果，本预检始终返回 `insufficient_evidence`、`candidate_eligible=false`，不能构造 `VerifiedDevelopment`。正式接线还需受控的真实执行上下文、可追溯的来源授权和独立真人审核、冻结回归的实际执行与重算、语音工件及 ASR/CER 验证、内部签发凭据和占用后的单次保留报告。它们均不得依赖调用者声称通过。

v3 语音包装已处理 `Limit` 且末帧为 EOS 的情况：有效 PCM 仍送交 ASR 并计算 CER，结束状态保持异常。旧的 `speech_number_evaluation::inspect_speech_output` 若被直接调用且 `ended_normally=false`，仍可能把末帧 EOS 当成内容码而判无效；不要将 v3 修复外推到该旧接口。上述文本复算仍不验证任何语音工件。评估源码身份发生变化，旧 v3 注册不会通过当前源码重验；保留原注册和二进制，用新目录重新冻结，不覆盖或静默迁移。

本语音评测切片不修改训练源码或 `number_development.rs` 的数据、冻结交换实现；相对于相同训练基线，不能仅凭它要求重新训练。它扩展了评测入口的预注册策略，评测程序和策略身份会改变，因此旧注册不得伪装迁移，应保留旧文件及原二进制，并用新评测程序选择新的注册目录。其他合并若改变训练实现或数据源码，须按其实际检查点身份单独判断兼容性。

本批后端修复改变了音频共用构建身份，新增的 v3 测试接缝也改变了按整文件计入的 v3 源码摘要；因此本批之前的音频训练状态仍会按身份不匹配拒绝恢复，不能套用上一段对单独语音评测切片的兼容说明。原文件和原二进制应保留，不能自动迁移。

后续审查修复把注册和评估的 PCM 零值规范化共用同一实现；按 IEEE-754 小端字节哈希、将正负零视为同一值的协议不变，并有固定参考样本。注册、数据和评估源码身份随实现变更而变化，旧冻结记录仍需保留原程序重验或在新目录重新冻结。

真实本地评估入口沿用训练协议：从模型目录、codec、实际数据快照和候选检查点计算身份，运行后重新核对；还记录评分/比较相关源码与锁定依赖的指纹，以及评估程序文件运行前后的 SHA-256。报告中的评分协议固定整数判定和静音字面检测方法。程序文件哈希是对磁盘文件的变化检查，不是操作系统对进程加载映像或实际计算的证明；来源、授权、人工标注等声明也不会因哈希存在就变真。

目前仍没有可信的开发集验收凭据。尤其是现有 v2 单文件数据会读取 test 的答案和音频，只能作已暴露的实验数据，不能接盲保留验收；真实来源、输入转写核验、输出语音听审、中文/英文与其他 Omni 回归若缺失均为证据不足。两道合成题的烟雾报告只能作为评分反例，不证明候选改善或真人泛化。

后续接线应满足以下顺序：

1. 在模型运行和任何保留敏感内容读取之前，持久冻结规则、评分实现、训练/开发数据和保留公开承诺、说话人/会话/录音/家族分组、固定交换映射、底座/codec/候选、评估器、R2T2/Breeze 身份和全部解码及回归参数。验证训练、开发与保留公开分组互斥；真实保留答案、盐和媒体不能作为开发输入。预注册文件必须不可静默覆盖并可复算其内容身份。
2. 由实际 Rust/Burn 本地执行路径生成逐题原始观察，保留双方原文、实际输入音频身份、条件、正常结束及必要的输出语音/转写记录。只依据真实数据规则和原始记录重新计算正确性与控制项；mock 推理、caller-supplied 报告、布尔声明、单独的哈希或自报 `passed` 都不能产生真实执行证明。中文/阿拉伯数字、不同数字、完整句静音数字及歧义例须使用固定判定口径。
3. 对独立原始案例和来源作成对统计：至少 30 个独立案例及说话人/会话/录音/家族，准确率差至少 5 个百分点，预注册的 Bonferroni/Clopper–Pearson 95% 区间下界严格大于零；全部条件的正常结束率和预注册能力回归不得退化。样本不足、依赖、未经核验的真人参考、缺失回归、输出音频/听审或任何控制项不满足时，不生成正式通过。
4. 只有实际执行路径及验证器完成上述检查后，才在模块内部创建绑定冻结协议、原始结果、候选和保留公开元数据指纹的不可伪造 `VerifiedDevelopment`；不能提供接收任意调用方布尔值或哈希的公开构造器。随后才使用同一本地账本原子占用，再读取并验证盲保留内容；中断仍视为消耗，不自动发布或启用候选。

这些措施为遵守协议的本地进程提供可审计的顺序和防误用约束；具有同一账户文件或进程控制权的人仍可绕过或伪造本地工件，不能把它们宣称为远程硬件认证。

## 候选格式解耦的原生开发门控（ADR-0009 / #90）

`omni_rsi::number_candidate_gate` 与无训练依赖的示例入口 `number_candidate_gate` 将预注册、原生开发复算和复核从 Rust/Burn 训练检查点、训练源码哈希以及离线 Python 拟合脚本彻底解耦，仅依赖推理后端 `B: Backend`（不要求 `training` / `AutodiffBackend` 特性）。

支持的候选产物（`CandidateArtifact`）：

- `StockBase`：未修改的官方 `LFM3-Omni` 底座目录（对照臂）。
- `StandaloneWeights`：独立 `LFM3-Omni` 权重目录（如 BaseRSI 原位改写单文件/分片 `model.safetensors`，或内置 `loop_config.json` 的打包权重）；检查解码与词表配置与底座一致并冻结完整权重与 codec 指纹。
- `LoopAdapter`：官方底座 + 经 `LoopAdapterConfig::validate` 与 `weights_sha256` 校验的 `loop-lfm3-v1` 适配器目录及冻结的 `LoopRuntimeOptions`（`depth`、`cd_omega_bits`、`cd_ref`、`anchor_only`）。

协议身份（`protocol.json`, `version = 2`）绑定任务规则、隔离 `layout.v3` 数据与分组、确定性不同答案一对一交换映射、公开盲保留元数据 v2 指纹、底座/codec/候选指纹、冻结解码参数（含 `f32`/`f16` 精度）、可选 R2T2/Breeze 指纹、五类回归输入以及**仅限评测与账本源码**的 `evaluation_code_sha256`；修改离线 Python 拟合脚本或遗留 Burn 训练源码不会破坏既有评测注册。

真实原生开发评估（`evaluate_development_native`）按臂依次加载底座与候选（`StandaloneWeights` 切换前先释放底座显存），对每题的原音、冻结交换音和等长静音使用全新 cache 推理，逐 token 增量同步写入 `0600` 权限的 `raw-observations.jsonl`，执行前后双重重验注册，按实际输入 PCM 与停止词策略重算正确率、正常结束率及 95% Bonferroni–Clopper–Pearson 成对区间，并在发布前调用 `recheck_candidate_report` 核对 `report.json` 与 `raw-observations.jsonl` 摘要一致。mock/注入路径（`evaluate_development_with`）与任何缺少五类回归或未核验真人来源/授权的真实运行均固定返回 `status = "insufficient_evidence"`、`candidate_eligible = false`，永不签发盲保留读取资格或自动启用候选。

示例命令（不依赖 `training` 特性，不读取盲保留秘密，不消耗真实盲保留账本）：

```sh
./scripts/cargo run --offline --locked --manifest-path crates/omni-rsi/Cargo.toml \
  --no-default-features --features native,metal --example number_candidate_gate -- \
  preregister --model "$MODEL" --data "$V3_DATA" --registration "$REG_DIR" \
  --loop-adapter "$LOOP_DIR" --precision f16

./scripts/cargo run --offline --locked --manifest-path crates/omni-rsi/Cargo.toml \
  --no-default-features --features native,metal --example number_candidate_gate -- \
  dev --model "$MODEL" --data "$V3_DATA" --registration "$REG_DIR" \
  --report-dir "$REPORT_DIR" --loop-adapter "$LOOP_DIR" --precision f16

./scripts/cargo run --offline --locked --manifest-path crates/omni-rsi/Cargo.toml \
  --no-default-features --features native,metal --example number_candidate_gate -- \
  recheck --model "$MODEL" --data "$V3_DATA" --registration "$REG_DIR" \
  --report-dir "$REPORT_DIR" --loop-adapter "$LOOP_DIR" --precision f16
```
