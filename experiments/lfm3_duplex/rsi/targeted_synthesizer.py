#!/usr/bin/env python3
"""Anti-collapse targeted hard-case synthesizer for RSI backbone (Phase A/B) and gates (Phase C).

Anti-collapse guarantees:
  1. NEVER trains on the student's own wrong answers!
  2. Backbone hard cases use Strong Teacher (Magpie LLM, or Frozen-Stock pure-text fallback)
     to generate concise natural spoken Chinese answers (20-65 chars, CJK >= 0.72, zero Markdown/
     bullets/English/repetition), synthesized in single clean `Calm_Woman` voice (12-codebook
     LiquidCodec) paired with 20 disjoint `RSI_USER_VOICES` user audio (160 ms `[T, 768]` enc).
  3. Timing hard cases generate adversarial 160 ms dual-track episodes with exact frame-level GT
     labels (`hesitation_false_pause`, `side_talk_readdress`, `barge_in`, `backchannel`, `idle_wait`).
  4. Strict `assert_zero_leakage` check against locked blind benchmarks AND current round canary.
  5. Enforces 30-40% new targeted hard cases + 60-70% stratified anchor replay pool mixing plan.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
RSI_DIR = Path(__file__).resolve().parent
for _p in (str(EXP_DUPLEX_DIR), str(DUPLEX_STUDIO_DIR), str(RSI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_stage1_zh_qa_dataset import ASR_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from build_stage1b_interleaved_dataset import TTS_INTERLEAVED_ZH_SYS
from build_v13_devnas_dataset import encode_stream_features_batched
from build_v14_route_a_dataset import (
    BAD_REPLY_SUBSTRINGS,
    EMOJI_RE,
    ascii_ratio,
    cjk_ratio,
    has_repetition_loop,
)
import local_hooks as LH
from magpie_client import MagpieChatClient, MagpieTtsClient, decode_audio_to_f32, trim_silence_f32
from rsi_ledger import (
    ASSISTANT_VOICE,
    DEFAULT_BACKBONE_LONG_CONTEXT_RATIO,
    MODEL_DIR,
    RSI_USER_VOICES,
    assert_zero_leakage,
    normalize_text,
)
from train_zh_duplex import _import_loop_lfm3, _resolve_device, _resolve_dtype
from user_simulator import (
    IN_CHUNK_SAMPLES,
    IN_SR,
    NOISE_FLOOR_LEVELS_DB,
    PITCH_POOL,
    SPEED_POOL,
    _pad_to_chunk_multiple,
    add_room_noise_f32,
    apply_off_axis_filter,
    synth_transient_cough_or_rustle,
    write_pcm_f32_wav,
)


def is_clean_teacher_spoken_reply(reply: str, user_text: str) -> bool:
    s = (reply or "").strip()
    if len(s) < 18 or len(s) > 68:
        return False
    if cjk_ratio(s) < 0.72 or ascii_ratio(s) > 0.10:
        return False
    if EMOJI_RE.search(s):
        return False
    if any(b in s for b in BAD_REPLY_SUBSTRINGS):
        return False
    if has_repetition_loop(s):
        return False
    if normalize_text(s) == normalize_text(user_text):
        return False
    if s[-1] not in "。！？~～":
        return False
    return True


# Curated zero-leakage multi-constraint QA fallback pairs (used if LLM batch falls short)
FALLBACK_MULTI_CONSTRAINT_QA_PAIRS: List[Tuple[str, str]] = [
    (
        "周末想带爸妈去郊区泡温泉，车程别超过一小时，预算人均三百以内，选哪种套餐最划算？",
        "建议挑周边一小时车程内的老牌温泉度假村，买含自助午餐的套票，人均三百以内就能兼顾舒适和省心。",
    ),
    (
        "我租的房子厨房特别小，想买台台式洗碗机，不用改水电、能放下三口人碗筷的怎么挑？",
        "直接选免安装水箱式四到六套台式洗碗机，不用打孔改管，放三口人日常碗筷刚好够用还省地方。",
    ),
    (
        "晚上容易失眠又不想吃安眠药，睡前一小时喝热牛奶还是泡脚更管用，别推荐剧烈运动？",
        "睡前一小时用四十度温水泡脚十五分钟最稳妥，配合关掉强光刷手机，比单喝热牛奶更容易放松入睡。",
    ),
    (
        "我想给六岁孩子挑一款入门滑板车，安全稳当一点，不要太重方便妈妈拎，选三轮还是两轮？",
        "六岁入门首选可折叠铝合金三轮宽踏板款，重心稳不容易侧翻，重量轻平时妈妈单手拎着也省力。",
    ),
    (
        "最近颈椎不太舒服，想换个护颈枕，我是习惯侧睡的，不要太硬也别买乳胶味重的，选哪种材质？",
        "习惯侧睡又怕异味的话，建议选分区高度适中的记忆棉或软管填充枕，能稳稳托住颈部空隙还不硌耳朵。",
    ),
    (
        "家里养了只短毛小狗，春天掉毛太厉害了，不想买太贵的吸尘器，五百块以内有什么好用的除毛办法？",
        "五百以内买台轻量有线大吸力吸尘器配宠物除毛刷，再备几个硅胶静电刷，沙发和床单清理起来又快又省钱。",
    ),
    (
        "下雨天运动鞋全湿透了，明天上午就要穿，不能用高温吹风机怕开胶，怎么干得最快？",
        "先把鞋垫和鞋带拆下来，鞋里塞满吸水性强的报纸或厨房纸，放在通风口配合冷风电扇吹，一晚基本能干透。",
    ),
    (
        "我打算自己在家做酸奶，不买专门的酸奶机，家里只有电饭锅和保温杯，哪个更容易成功？",
        "用电饭锅的保温功能更容易控温，牛奶加菌粉拌匀装进无油玻璃碗里，保温六到八小时就能凝固成型。",
    ),
    (
        "夏天开车进地下车库后前挡风玻璃起雾，开热风太闷开窗又下雨，怎么除雾既快又凉快？",
        "直接打开空调制冷开关并调到前挡风除雾模式，外循环吹十几秒就能迅速把玻璃上的湿气吹干，车里也凉快。",
    ),
    (
        "我想每天背二十个英语单词，平时通勤坐地铁只有碎片时间，不想花钱买课，用什么方法最容易坚持？",
        "用免费单词软件选例句跟读模式，早上地铁上新学二十个，晚上下班复习一遍，靠固定通勤场景最容易养成习惯。",
    ),
    (
        "不锈钢保温杯用久了里面有一层茶垢，不敢用钢丝球怕刮花内胆，家里常见材料怎么洗最干净？",
        "倒一勺食用小苏打或柠檬酸，加热水泡二十分钟，再用柔软的杯刷轻轻一涮，茶垢就能掉干净还不伤内胆。",
    ),
    (
        "准备周末请四个朋友来家吃晚饭，我就一个炒锅一个电饭煲，想一小时搞定四菜一汤怎么安排？",
        "先用电饭煲蒸米饭，顺手炖一锅排骨玉米汤，再做两道快手凉拌菜和两道爆炒热菜，一小时足够准时开饭。",
    ),
    (
        "笔记本电脑键盘不小心洒了半杯白开水，现在还能开机，我应该直接擦干继续用还是立刻关机？",
        "千万别继续用，立刻长按电源关机并拔掉电源，把电脑倒扣在吸水毛巾上通风晾干至少两天，防止主板短路。",
    ),
    (
        "家里老人血压偏高平时爱喝汤，医生让少油少盐，怎么炖汤才能清淡不寡淡老人还爱喝？",
        "多用菌菇、番茄、玉米和海带这类自带鲜味的食材吊味，肉类提前焯水撇油，起锅前少放一点盐就够鲜香。",
    ),
    (
        "刚买回来的牛仔裤怕第一次洗掉色严重，也不想拿去干洗，在家手洗怎么固色最省事？",
        "冷水里加一勺食盐或少许白醋，把牛仔裤翻面浸泡二十分钟再轻揉漂净，阴凉处反面晾干就能明显减少掉色。",
    ),
    (
        "办公室午休只有半小时，趴在桌上睡胳膊发麻还容易胃胀，预算一百以内买什么午睡装备实用？",
        "一百以内买个中空立式午睡抱枕配一个小颈枕最实用，既能垫高头部避免压迫胳膊和胃部，收起来也不占地方。",
    ),
]


# Curated zero-leakage long-context multi-clause narrative QA pairs (target ~6-15 s with natural breath pauses)
FALLBACK_LONG_CONTEXT_QA_PAIRS: List[Dict[str, Any]] = [
    {
        "clauses": [
            "前几天我在阳台移栽了两盆薄荷，换了新买的营养土后浇了一次透水。",
            "这几天太阳特别晒，我发现顶上嫩叶边缘开始发蔫发卷，土表也有点发白。",
        ],
        "final_question": "现在应该赶紧挪到散光通风处，还是先剪掉蔫掉的枝条再补水？",
        "assistant_text": "刚移栽服盆期别暴晒，先搬到阴凉散光通风处缓苗，等盆土表面干透再少量补水，不用急着大剪枝。",
    },
    {
        "clauses": [
            "我家客厅朝北平时采光偏暗，回南天的时候瓷砖地面老是返潮滑溜溜的。",
            "之前买过那种盒装除湿剂放角落，两天就装满水根本不管用。",
        ],
        "final_question": "预算一千左右买台家用除湿机，选日除湿量多少升的才够四十平米客厅？",
        "assistant_text": "四十平米客厅建议选日除湿量二十升以上的压缩机除湿机，带干衣和定时功能，预算一千元左右刚好够用。",
    },
    {
        "clauses": [
            "上周我把家里用了三年的机械键盘拆开清理灰尘，把键帽全都泡温水洗干净了。",
            "装回去之后空格键按下去回弹有点发涩，敲字的时候还带着弹簧杂音。",
        ],
        "final_question": "这种情况是不是卫星轴里的润滑脂被擦掉了，自己抹点硅脂就能修好？",
        "assistant_text": "大概率是卫星轴钢丝缺润滑或者卡扣没按平，拆下空格键检查卡位，在钢丝拐角涂少许键盘润滑脂就能顺滑。",
    },
    {
        "clauses": [
            "我最近晚上坚持慢跑五公里，每次跑完前二十分钟状态还挺轻松。",
            "但只要一停下来拉伸，左右膝盖外侧就会隐隐发酸，下楼梯时尤其明显。",
        ],
        "final_question": "这是跑鞋缓震衰减了还是步频太慢，接下来应该怎么调整训练？",
        "assistant_text": "膝盖外侧发酸多和髂胫束紧张或步幅过大有关，建议先减量休跑几天，之后提高步频并加强臀中肌力量训练。",
    },
    {
        "clauses": [
            "前天家里炖了一大锅萝卜牛骨汤，喝完剩下的我就连砂锅一起放凉进了冰箱。",
            "今天拿出来加热想接着喝，发现表面凝了一层厚厚的白油，汤也变得有点浑浊。",
        ],
        "final_question": "把浮油撇掉以后彻底煮沸再喝安全吗，还是放超过两天就该倒掉？",
        "assistant_text": "冷藏保存两天内如果闻着没酸味没发黏，撇掉浮油大火煮沸五分钟还能喝，但别再反复二次加热存放。",
    },
    {
        "clauses": [
            "我平时在家办公需要同时开视频会议和查表格，笔记本自带屏幕看着实在太挤。",
            "书桌进深只有五十五厘米，放太大的显示器怕离眼睛太近看着头晕。",
        ],
        "final_question": "这种浅书桌选二十四寸还是二十七寸显示器，分辨率怎么搭最舒服？",
        "assistant_text": "五十五厘米进深选二十四寸配二千分辨率或二十七寸挂支架后移最舒服，字体清晰不累眼也不占桌面空间。",
    },
    {
        "clauses": [
            "今年秋天我买了一双翻毛皮短靴，上周出门不小心踩进积水坑溅了好多泥点。",
            "干了以后我拿湿纸巾使劲擦，结果泥没擦干净反倒把那一块皮面擦发白了。",
        ],
        "final_question": "翻毛皮沾泥又擦发白了，用生胶刷配合专门清洗剂还能恢复原样吗？",
        "assistant_text": "别再用湿纸巾揉搓了，等鞋面彻底干透后用生胶刷顺着同一方向轻刷去泥，再喷点翻毛皮补色护理剂即可。",
    },
    {
        "clauses": [
            "爸妈住的老小区没有电梯，他们平时买菜提重物上下五楼越来越吃力。",
            "我想给他们买辆能爬楼梯的便携买菜车，既要稳当又得方便在门厅折叠收纳。",
        ],
        "final_question": "那种三轮三角爬楼轮实用吗，选购时重点看轮子材质还是车架承重？",
        "assistant_text": "三角爬楼轮拉重物确实省力不少，重点选静音实心橡胶轴承轮和加厚铝合金车架，转弯顺手老人拎着也轻便。",
    },
    {
        "clauses": [
            "我在厨房灶台旁边摆了一排玻璃调料瓶，用了半年瓶身摸上去全是一层黏腻油膜。",
            "光用冷水配洗洁精冲半天还是滑手，又担心用钢丝球会把瓶身标签刮花。",
        ],
        "final_question": "拿热水化开食用碱还是白醋来泡玻璃瓶，去油膜最省力还不伤盖子？",
        "assistant_text": "温热水加两勺食用小苏打浸泡十五分钟最省力，油膜软化后用海绵轻轻一擦就亮，塑料盖子也不会变形受损。",
    },
    {
        "clauses": [
            "最近准备考驾照科目三路考，白天教练带着练直线行驶和靠边停车还算稳。",
            "但每次一到路口模拟灯光语音播报，我一紧张就容易把远近光交替拨错档位。",
        ],
        "final_question": "考前这两天怎么记灯光操作口诀最不容易忘，上车前要先检查什么？",
        "assistant_text": "记住超车通过路口和拱桥全用远近交替，会车跟车照明好一律近光，上车前先确认拨杆归零再放稳心态。",
    },
    {
        "clauses": [
            "我养了两只虎皮鹦鹉放在客厅靠窗边，平时喂谷子和小米它们精神都挺好。",
            "这几天早晚温差特别大，早上起来看到其中一只老是蓬着羽毛缩在站杆角落。",
        ],
        "final_question": "这种情况是不是受凉感冒了，我该赶紧加保温灯还是先移离风口观察？",
        "assistant_text": "炸毛嗜睡很可能是着凉了，立刻把鸟笼挪到避风温暖处并用布遮住三面保温，若排便发稀要尽快找异宠医生。",
    },
    {
        "clauses": [
            "我们部门下周要办一场二十人的户外团建野餐，预算有限大家都想吃得丰富点。",
            "场地规定严禁使用明火和炭火烧烤，而且周围一公里内没有便利店可以临时补货。",
        ],
        "final_question": "在不能用明火的前提下，提前准备哪些耐放又好吃的野餐主食和小吃最稳妥？",
        "assistant_text": "建议提前备好三明治饭团卤味拼盘和切盒水果，配保温箱装冰镇饮品和折叠垃圾袋，不用生火也吃得丰盛。",
    },
    {
        "clauses": [
            "家里衣柜用了五年多，最近推拉门滑动时轨道里总发出刺耳的咯吱摩擦声。",
            "我拿手电筒照了一下底轨，里面卡了不少头发丝和积灰，滑轮好像有点歪了。",
        ],
        "final_question": "清完轨道灰尘后能不能喷点食用油润滑，还是必须买专门的干性润滑喷雾？",
        "assistant_text": "千万别喷食用油，容易沾灰结垢越滑越涩，先用吸尘器清干净底轨，再喷少许硅基干性润滑剂并调正滑轮。",
    },
    {
        "clauses": [
            "我平时喜欢在家烤戚风蛋糕，严格照着方子称了面粉鸡蛋和细砂糖的重量。",
            "每次进烤箱前二十分钟发得特别高，可一拿出来倒扣放凉中间就会塌出一个大坑。",
        ],
        "final_question": "戚风出炉塌陷主要是蛋白霜打发不到位，还是烤温偏高里面根本没烤熟？",
        "assistant_text": "多半是底火偏高导致外熟内湿，或者蛋白打发偏软，建议调低十度延长十分钟烘烤，出炉轻震一下立刻倒扣。",
    },
    {
        "clauses": [
            "这个月准备自驾去川西高原玩四天，同行有两位平时很少运动的普通上班族朋友。",
            "大家最担心的就是第一天上到海拔三千五百米左右晚上头疼睡不着觉。",
        ],
        "final_question": "出发前需要提前吃抗高反药物吗，还是第一晚选低海拔镇子住宿更管用？",
        "assistant_text": "梯度适应最管用，第一晚尽量住在海拔三千米以下休整，白天放慢动作别剧烈奔跑，车上备好便携氧气和止痛药。",
    },
    {
        "clauses": [
            "我新买了一口无涂层铸铁炒锅，按照说明抹油小火开锅后前两次炒青菜挺顺滑。",
            "昨晚炒了一道番茄炒蛋忘记立刻刷锅，今早起来发现锅底边缘居然泛起一层红锈。",
        ],
        "final_question": "铸铁锅刚起一点浮锈怎么处理最彻底，以后炒完酸性菜要怎么养护防锈？",
        "assistant_text": "用百洁布蘸小苏打把浮锈刷净，小火烘干后薄薄抹一层食用油就行，以后炒完番茄及时清洗擦干再涂油防锈。",
    },
    {
        "clauses": [
            "孩子今年上小学三年级，最近写作业特别磨蹭，半小时的数学题能拖到快两小时。",
            "我们在旁边一催他他就闹脾气擦本子，不看着他又忍不住摆弄铅笔橡皮走神。",
        ],
        "final_question": "想帮他养成专注写作业的习惯，用番茄钟分段计时配桌面清空管用吗？",
        "assistant_text": "把桌面多余文具收干净，用二十分钟番茄钟分段计时并约定完成就自由休息，比全程盯着催促更容易建立专注感。",
    },
    {
        "clauses": [
            "我家卫生间是暗卫没有窗户，洗完澡水汽排不出去，镜子和吊顶老是挂满水珠。",
            "原装排气扇开了半小时声音特别响，可屋里的潮味还是散得很慢。",
        ],
        "final_question": "这种情况换一台大风量静音浴霸兼排风管用吗，还要检查止逆阀有没有卡死？",
        "assistant_text": "先拆开检查烟道止逆阀是不是卡死漏风，再换一台风量够大的双电机静音换气浴霸，排湿速度能快一大截。",
    },
]


def plan_backbone_qa_quota(
    target_count: int,
    long_context_ratio: float = DEFAULT_BACKBONE_LONG_CONTEXT_RATIO,
) -> Tuple[int, int]:
    """Split `target_count` backbone hard cases into `(short_count, long_context_count)`.

    Guarantees `long_context_count >= ceil(target_count * long_context_ratio)` so `>= 35%`
    long-context multi-clause narrative QA is enforced deterministically.
    """
    n = max(0, int(target_count))
    ratio = float(long_context_ratio)
    if not (0.0 <= ratio <= 1.0):
        raise ValueError(f"long_context_ratio must be within [0.0, 1.0], got {ratio}")
    long_count = min(n, int(math.ceil(n * ratio)))
    short_count = max(0, n - long_count)
    return short_count, long_count


def compose_long_context_user_audio(
    segment_pcms: Sequence[np.ndarray],
    *,
    pause_chunks: Sequence[int],
    noise_db: Optional[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Compose multi-clause long-context user audio with natural 320-480 ms mid-narrative breath pauses."""
    if not segment_pcms:
        return np.zeros(IN_CHUNK_SAMPLES, dtype=np.float32)
    pieces: List[np.ndarray] = []
    for idx, seg in enumerate(segment_pcms):
        pieces.append(_pad_to_chunk_multiple(np.asarray(seg, dtype=np.float32)))
        if idx < len(segment_pcms) - 1:
            p_ch = max(1, int(pause_chunks[idx])) if idx < len(pause_chunks) else 2
            pieces.append(np.zeros(p_ch * IN_CHUNK_SAMPLES, dtype=np.float32))
    wav = np.concatenate(pieces).astype(np.float32, copy=False)
    return add_room_noise_f32(wav, noise_db, rng)


def _generate_long_context_teacher_qa_pairs(
    chat_client: MagpieChatClient,
    clusters: Sequence[Dict[str, Any]],
    target_count: int,
    round_id: int,
    extra_forbidden_norms: Set[str],
) -> List[Dict[str, Any]]:
    """Generate zero-leakage multi-clause narrative QA pairs (~6-15 s spoken with natural pauses)."""
    if target_count <= 0:
        return []
    cluster_hints = [f"- {c['cluster_id']}: {c['description']}" for c in clusters[:4]]
    hint_block = "\n".join(cluster_hints) if cluster_hints else "- 长上下文多子句流式语音理解与紧扣前文细节直答"

    pairs: List[Dict[str, Any]] = []
    seen_norms: Set[str] = set(extra_forbidden_norms)

    if chat_client.available:
        batch_size = 8
        n_batches = max(2, int(math.ceil((target_count * 1.65 + 8) / float(batch_size))))
        domains = [
            "阳台绿植与家庭园艺", "家电选购与返潮除湿", "数码外设与电脑故障",
            "慢跑健身与运动护具", "家常烹饪与食材保存", "居家办公与桌面布置",
            "鞋服护理与换季收纳", "老人照护与无障碍好物", "厨房去油与清洁保养",
            "驾考出行与自驾攻略", "家庭宠物与日常照护", "户外野餐与团建筹备",
            "家具五金与小修小补", "烘焙手作与厨具养护", "亲子习惯与家庭学习",
            "卫生间防潮与老房改善",
        ]
        for b_idx in range(n_batches):
            if len(pairs) >= target_count:
                break
            dom = domains[(round_id * 5 + b_idx) % len(domains)]
            sys_p = (
                "你是中文全双工语音助手长上下文训练数据专家。请生成真实自然的多子句长叙事口语问答对，"
                "专门训练模型在听完6-15秒连续多段背景叙述（带自然气口停顿）后精准结合前文条件直答。\n"
                "硬性规范：\n"
                "1. clauses：2-3句自然中文口语背景叙事，每句14-26字，总字数控制在34-58字，包含具体限制或痛点细节。\n"
                "2. final_question：14-28字结尾向助手提问，必须依赖前文clauses里的具体细节才能答准。\n"
                "3. assistant_text：22-62字自然简洁口语中文直答，紧扣前文所有细节，无Markdown/序号/列表/英文/复读，以句号/问号/感叹号结尾。\n"
                "4. 绝对禁止涉及：成都飞深圳/双流/天府/早班机/拍夜景/橘猫/猫粮/手冲咖啡/耶加雪菲/牙医/冲锋衣/出国转机/联程票/结婚观念/火锅料/小明小红/会议室/牛肉面/图书馆/鞋柜。\n"
                '只输出合法JSON数组：[{"clauses": ["子句1", "子句2"], "final_question": "...", "assistant_text": "..."}]'
            )
            user_p = (
                f"第 {round_id} 轮长上下文主干补强（第 {b_idx + 1} 批），重点修复：\n{hint_block}\n"
                f"本批主题域：{dom}。请生成 {batch_size} 条话题互不重复、口语自然的长叙事问答对。"
            )
            parsed = chat_client.chat_json(sys_p, user_p, max_tokens=2600, temperature=0.75)
            if not isinstance(parsed, list):
                continue
            for row in parsed:
                if not isinstance(row, dict):
                    continue
                raw_clauses = row.get("clauses")
                fq = str(row.get("final_question", "")).strip()
                a = str(row.get("assistant_text", "")).strip()
                if not isinstance(raw_clauses, list) or not (2 <= len(raw_clauses) <= 3):
                    continue
                clauses = [str(c).strip() for c in raw_clauses if str(c).strip()]
                if len(clauses) != len(raw_clauses):
                    continue
                if any(len(c) < 10 or len(c) > 36 or cjk_ratio(c) < 0.70 for c in clauses):
                    continue
                if len(fq) < 10 or len(fq) > 38 or cjk_ratio(fq) < 0.70:
                    continue
                full_u = "".join(clauses) + fq
                if len(full_u) < 38 or len(full_u) > 105:
                    continue
                if not is_clean_teacher_spoken_reply(a, full_u):
                    continue
                item_obj = {
                    "clauses": clauses,
                    "final_question": fq,
                    "user_text": full_u,
                    "assistant_text": a,
                }
                try:
                    assert_zero_leakage(
                        [item_obj],
                        context="synth_backbone_long_context_qa",
                        allow_val_voices=False,
                        extra_forbidden_norms=seen_norms,
                    )
                except Exception:
                    continue
                pairs.append({
                    **item_obj,
                    "context_style": "long_context_narrative",
                    "source": f"rsi_r{round_id}_teacher_long_ctx",
                })
                seen_norms.add(normalize_text(full_u))
                seen_norms.add(normalize_text(fq))
                seen_norms.add(normalize_text(a))
                if len(pairs) >= target_count:
                    break

    for fb in FALLBACK_LONG_CONTEXT_QA_PAIRS:
        if len(pairs) >= target_count:
            break
        clauses = list(fb["clauses"])
        fq = str(fb["final_question"]).strip()
        a = str(fb["assistant_text"]).strip()
        full_u = "".join(clauses) + fq
        item_obj = {
            "clauses": clauses,
            "final_question": fq,
            "user_text": full_u,
            "assistant_text": a,
        }
        try:
            assert_zero_leakage(
                [item_obj],
                context="synth_backbone_long_context_fallback",
                allow_val_voices=False,
                extra_forbidden_norms=seen_norms,
            )
        except Exception:
            continue
        pairs.append({
            **item_obj,
            "context_style": "long_context_narrative",
            "source": f"rsi_r{round_id}_fallback_long_ctx",
        })
        seen_norms.add(normalize_text(full_u))
        seen_norms.add(normalize_text(fq))
        seen_norms.add(normalize_text(a))

    return pairs[:target_count]


def _generate_teacher_qa_pairs(
    chat_client: MagpieChatClient,
    clusters: Sequence[Dict[str, Any]],
    target_count: int,
    round_id: int,
    extra_forbidden_norms: Set[str],
) -> List[Dict[str, str]]:
    """Generate fresh multi-constraint / clarity / anti-repetition QA pairs via Strong Teacher LLM."""
    cluster_hints = [
        f"- {c['cluster_id']}: {c['description']}"
        for c in clusters[:4]
    ]
    hint_block = "\n".join(cluster_hints) if cluster_hints else "- 多约束中文口语问答与清晰自然发声"

    pairs: List[Dict[str, str]] = []
    seen_norms: Set[str] = set(extra_forbidden_norms)

    if chat_client.available:
        batch_size = 12
        n_batches = max(2, int(math.ceil((target_count * 1.45 + 8) / float(batch_size))))
        domains = [
            "居家生活与小家电选购", "健康作息与家常饮食", "短途出行与城市通勤",
            "数码办公与设备故障", "亲子陪伴与日常学习", "户外运动与鞋服护理",
            "厨房收纳与食材保鲜", "租房布置与水电维修", "宠物日常与居家清洁",
            "节假日安排与待客做菜", "老人照护与季节养生", "园艺绿植与阳台打理",
            "自驾用车与雨雪保养", "效率工具与时间规划", "理财省钱与理性消费",
            "社交礼仪与职场沟通",
        ]
        for b_idx in range(n_batches):
            if len(pairs) >= target_count:
                break
            dom = domains[(round_id * 3 + b_idx) % len(domains)]
            sys_p = (
                "你是中文语音助手高质量训练数据专家。请严格围绕指定短板生成真实口语问答对。\n"
                "硬性规范：\n"
                "1. user_text：18-52字自然中文口语提问，优先包含2-3个具体约束条件、句中改口（如“哦对了别买…”）或易错简短问句。\n"
                "2. assistant_text：22-62字自然简洁口语中文直答，逐条回应所有约束，不要废话、不要Markdown/序号/列表/英文/复读，必须以句号/问号/感叹号结尾。\n"
                "3. 绝对禁止涉及：成都飞深圳/双流/天府/早班机/拍夜景/橘猫/猫粮/手冲咖啡/耶加雪菲/牙医/冲锋衣/出国转机/联程票/结婚观念/火锅料/小明小红/会议室/牛肉面/图书馆/鞋柜。\n"
                '只输出合法JSON数组：[{"user_text": "...", "assistant_text": "..."}]'
            )
            user_p = (
                f"第 {round_id} 轮定向补强（第 {b_idx + 1} 批），重点修复以下短板：\n{hint_block}\n"
                f"本批主题域：{dom}。请生成 {batch_size} 条话题互不重复、切入角度新颖的全新口语问答对。"
            )
            parsed = chat_client.chat_json(sys_p, user_p, max_tokens=2200, temperature=0.75)
            if not isinstance(parsed, list):
                continue
            for row in parsed:
                if not isinstance(row, dict):
                    continue
                u = str(row.get("user_text", "")).strip()
                a = str(row.get("assistant_text", "")).strip()
                if len(u) < 8 or len(u) > 64 or cjk_ratio(u) < 0.70:
                    continue
                if not is_clean_teacher_spoken_reply(a, u):
                    continue
                try:
                    assert_zero_leakage(
                        [{"user_text": u, "assistant_text": a}],
                        context="synth_backbone_qa",
                        allow_val_voices=False,
                        extra_forbidden_norms=seen_norms,
                    )
                except Exception:
                    continue
                pairs.append({"user_text": u, "assistant_text": a, "source": f"rsi_r{round_id}_teacher"})
                seen_norms.add(normalize_text(u))
                seen_norms.add(normalize_text(a))
                if len(pairs) >= target_count:
                    break

    # Fill any remainder from curated fallback pairs
    for u, a in FALLBACK_MULTI_CONSTRAINT_QA_PAIRS:
        if len(pairs) >= target_count:
            break
        try:
            assert_zero_leakage(
                [{"user_text": u, "assistant_text": a}],
                context="synth_backbone_fallback",
                allow_val_voices=False,
                extra_forbidden_norms=seen_norms,
            )
        except Exception:
            continue
        pairs.append({"user_text": u, "assistant_text": a, "source": f"rsi_r{round_id}_fallback"})
        seen_norms.add(normalize_text(u))
        seen_norms.add(normalize_text(a))

    return pairs[:target_count]


def synthesize_backbone_hard_cases(
    out_dir: Path,
    *,
    chat_client: MagpieChatClient,
    tts_client: MagpieTtsClient,
    failure_clusters: Sequence[Dict[str, Any]],
    target_count: int = 44,
    long_context_ratio: float = DEFAULT_BACKBONE_LONG_CONTEXT_RATIO,
    round_id: int = 1,
    seed: int = 20261225,
    extra_forbidden_norms: Optional[Set[str]] = None,
    device: str = "mps",
) -> Dict[str, Any]:
    """Synthesize mixed short + long-context (>=35%) backbone hard cases with 160 ms enc + 12-codebook codec."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "rsi_backbone_hard.jsonl"
    enc_path = out_dir / "rsi_enc_cache.pt"
    codec_path = out_dir / "rsi_codec_cache.pt"
    meta_path = out_dir / "backbone_synth_meta.json"

    if jsonl_path.is_file() and enc_path.is_file() and codec_path.is_file() and meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    rng = random.Random(seed + round_id * 313)
    np_rng = np.random.default_rng(seed + round_id * 313)
    forbidden = set(extra_forbidden_norms or set())

    short_quota, long_quota = plan_backbone_qa_quota(target_count, long_context_ratio=long_context_ratio)
    long_pairs = _generate_long_context_teacher_qa_pairs(
        chat_client, failure_clusters, long_quota, round_id, forbidden
    )
    for lp in long_pairs:
        forbidden.add(normalize_text(lp["user_text"]))
        forbidden.add(normalize_text(lp["final_question"]))
        forbidden.add(normalize_text(lp["assistant_text"]))

    short_pairs = _generate_teacher_qa_pairs(
        chat_client, failure_clusters, short_quota, round_id, forbidden
    )
    for sp_row in short_pairs:
        sp_row["context_style"] = "short_multi_constraint"

    qa_pairs: List[Dict[str, Any]] = list(short_pairs) + list(long_pairs)
    rng.shuffle(qa_pairs)
    print(
        f"[Synth-Backbone] Generated {len(qa_pairs)} teacher-verified zero-leakage QA pairs "
        f"(short={len(short_pairs)}, long_context={len(long_pairs)} [{len(long_pairs)/max(1,len(qa_pairs)):.1%}]).",
        flush=True,
    )

    # Assign 20 disjoint RSI user voices + speed/pitch/noise; assistant is always clean Calm_Woman
    voices = list(RSI_USER_VOICES)
    rng.shuffle(voices)
    tts_jobs: List[Tuple[str, str, float, int]] = []
    specs: List[Dict[str, Any]] = []
    for i, qa in enumerate(qa_pairs):
        v = voices[i % len(voices)]
        spd = rng.choice(SPEED_POOL)
        pit = rng.choice(PITCH_POOL)
        ndb = rng.choice(NOISE_FLOOR_LEVELS_DB)
        cid = f"rsi_r{round_id:02d}_bb_{i+1:03d}"
        is_long = qa.get("context_style") == "long_context_narrative"
        clauses = list(qa.get("clauses", []))
        fq = str(qa.get("final_question", "")).strip()
        pause_chunks = [rng.choice((2, 3)) for _ in range(len(clauses))] if is_long else []
        spec = {
            "clip_id": cid,
            "asst_codec_id": f"{cid}_asst",
            "context_style": "long_context_narrative" if is_long else "short_multi_constraint",
            "user_text": qa["user_text"],
            "assistant_text": qa["assistant_text"],
            "user_voice": v,
            "assistant_voice": ASSISTANT_VOICE,
            "speed": spd,
            "pitch": pit,
            "noise_db": ndb,
            "source": qa["source"],
        }
        if is_long:
            spec["clauses"] = clauses
            spec["final_question"] = fq
            spec["pause_chunks"] = pause_chunks
            for cl in clauses:
                tts_jobs.append((cl, v, spd, pit))
            tts_jobs.append((fq, v, spd, pit))
        else:
            tts_jobs.append((qa["user_text"], v, spd, pit))
        tts_jobs.append((qa["assistant_text"], ASSISTANT_VOICE, 1.0, 0))
        specs.append(spec)

    assert_zero_leakage(specs, context="synth_backbone_specs", allow_val_voices=False, extra_forbidden_norms=set(extra_forbidden_norms or set()))

    print(f"[Synth-Backbone] Synthesizing {len(tts_jobs)} cached MiniMax MP3 clips...", flush=True)
    mp3_map = tts_client.synthesize_batch_mp3(tts_jobs, skip_errors=True)

    # Decode user audio (16 kHz + natural breath pauses for long context + noise) & assistant audio (24 kHz clean) in RAM
    user_wavs: List[Tuple[str, np.ndarray]] = []
    asst_wavs_24k: List[Tuple[str, np.ndarray]] = []
    user_durations_s: Dict[str, float] = {}
    for sp in specs:
        a_key = (sp["assistant_text"], ASSISTANT_VOICE, 1.0, 0)
        if a_key not in mp3_map:
            continue
        if sp["context_style"] == "long_context_narrative":
            seg_texts = list(sp["clauses"]) + [sp["final_question"]]
            seg_keys = [(st, sp["user_voice"], sp["speed"], sp["pitch"]) for st in seg_texts]
            if any(k not in mp3_map for k in seg_keys):
                continue
            seg_pcms = [trim_silence_f32(decode_audio_to_f32(mp3_map[k], sample_rate=IN_SR)) for k in seg_keys]
            u16 = compose_long_context_user_audio(
                seg_pcms,
                pause_chunks=sp["pause_chunks"],
                noise_db=sp["noise_db"],
                rng=np_rng,
            )
        else:
            u_key = (sp["user_text"], sp["user_voice"], sp["speed"], sp["pitch"])
            if u_key not in mp3_map:
                continue
            u16 = trim_silence_f32(decode_audio_to_f32(mp3_map[u_key], sample_rate=IN_SR))
            u16 = add_room_noise_f32(u16, sp["noise_db"], np_rng)
        a24 = trim_silence_f32(decode_audio_to_f32(mp3_map[a_key], sample_rate=24_000), sr=24_000, pad_ms=80)
        user_wavs.append((sp["clip_id"], u16))
        asst_wavs_24k.append((sp["asst_codec_id"], a24))
        user_durations_s[sp["clip_id"]] = round(float(u16.size) / float(IN_SR), 2)

    # Extract exact 160 ms [T, 768] pre-projector features + 12-codebook LiquidCodec frames
    dev = _resolve_device(device)
    dtype = _resolve_dtype("bf16", dev)
    loop_mod = _import_loop_lfm3()
    full_omni, processor = loop_mod.load_lfm3_omni_full(str(MODEL_DIR), device=dev, dtype=dtype)
    full_omni.eval()
    try:
        print(f"[Synth-Backbone] Extracting 160 ms AudioEncoderStream [T, 768] for {len(user_wavs)} clips...", flush=True)
        enc_cache = encode_stream_features_batched(full_omni, processor, user_wavs, dev, dtype, batch_size=16)
    finally:
        del full_omni, processor
        if dev == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    print(f"[Synth-Backbone] Encoding 12-codebook LiquidCodec frames for {len(asst_wavs_24k)} Calm_Woman answers...", flush=True)
    codec, codec_dev = LH.get_liquid_codec(model_dir=str(MODEL_DIR), device=dev)
    codec_cache: Dict[str, torch.Tensor] = {}
    eos_cap = 2015
    for asst_id, a24 in asst_wavs_24k:
        if a24.size < 480:
            continue
        peak = float(np.max(np.abs(a24)))
        arr = (a24 * (0.92 / peak)) if peak > 0.95 else a24
        wav_t = torch.tensor(arr, dtype=torch.float32, device=codec_dev).unsqueeze(0)
        with torch.no_grad():
            codes = codec.encode(wav_t).audio_codes  # [1, 12, F]
        frames_t = codes[0].transpose(0, 1).to("cpu").clamp(0, eos_cap - 1).to(torch.int16)
        if frames_t.shape[0] > 0:
            codec_cache[asst_id] = frames_t

    valid_rows: List[Dict[str, Any]] = []
    for sp in specs:
        if sp["clip_id"] in enc_cache and sp["asst_codec_id"] in codec_cache:
            row_out: Dict[str, Any] = {
                "id": sp["clip_id"],
                "clip_id": sp["clip_id"],
                "asst_codec_id": sp["asst_codec_id"],
                "task": "speech_qa_nothink",
                "context_style": sp["context_style"],
                "user_duration_s": user_durations_s.get(sp["clip_id"]),
                "user_text": sp["user_text"],
                "assistant_text": sp["assistant_text"],
                "user_voice": sp["user_voice"],
                "assistant_voice": sp["assistant_voice"],
                "system_prompt": QA_SYSTEM_PROMPT,
                "source": sp["source"],
            }
            if sp["context_style"] == "long_context_narrative":
                row_out["clauses"] = sp["clauses"]
                row_out["final_question"] = sp["final_question"]
                row_out["pause_chunks"] = sp["pause_chunks"]
            valid_rows.append(row_out)

    long_rows = [r for r in valid_rows if r.get("context_style") == "long_context_narrative"]
    short_rows = [r for r in valid_rows if r.get("context_style") != "long_context_narrative"]
    long_share = round(len(long_rows) / float(max(1, len(valid_rows))), 4)
    if long_context_ratio >= 0.35 and valid_rows and long_share < 0.35:
        raise RuntimeError(
            f"Long-context backbone share fell below 0.35 floor: {len(long_rows)}/{len(valid_rows)} ({long_share:.4f})"
        )
    long_durs = [float(r["user_duration_s"]) for r in long_rows if r.get("user_duration_s") is not None]
    long_dur_stats = (
        {
            "min_s": round(min(long_durs), 2),
            "mean_s": round(sum(long_durs) / float(len(long_durs)), 2),
            "max_s": round(max(long_durs), 2),
        }
        if long_durs
        else {}
    )

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in valid_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    torch.save(enc_cache, enc_path)
    torch.save(codec_cache, codec_path)

    meta = {
        "round_id": round_id,
        "count": len(valid_rows),
        "short_context_count": len(short_rows),
        "long_context_count": len(long_rows),
        "long_context_share": long_share,
        "target_long_context_ratio": round(float(long_context_ratio), 4),
        "long_context_duration_s_stats": long_dur_stats,
        "jsonl_path": str(jsonl_path),
        "enc_cache_path": str(enc_path),
        "codec_cache_path": str(codec_path),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "tts_stats": dict(tts_client.stats),
        "replay_mix_contract": {
            "rsi_targeted_share": 0.34,
            "anchor_replay_share": 0.66,
            "speech_asr_min_share": 0.20,
            "text_qa_min_share": 0.15,
            "long_context_min_share": 0.35 if long_context_ratio >= 0.35 else round(float(long_context_ratio), 4),
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def synthesize_timing_hard_cases(
    out_dir: Path,
    *,
    chat_client: MagpieChatClient,
    tts_client: MagpieTtsClient,
    failure_clusters: Sequence[Dict[str, Any]],
    target_count: int = 30,
    round_id: int = 1,
    seed: int = 20261225,
    extra_forbidden_norms: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Synthesize adversarial 160 ms dual-track timing episodes with exact GT labels for Phase C."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "rsi_timing_train.jsonl"
    meta_path = out_dir / "timing_synth_meta.json"

    if jsonl_path.is_file() and meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    # Reuse scenario generator with distinct seed namespace for adversarial timing training
    from user_simulator import plan_simulation_scenarios

    forbidden = set(extra_forbidden_norms or set())
    planned = plan_simulation_scenarios(
        chat_client,
        total_episodes=target_count,
        round_id=round_id + 100,
        seed=seed + 777,
        extra_forbidden_norms=forbidden,
        use_val_voices=False,
        balanced=True,
    )

    # Pre-synthesize all user segments in parallel
    jobs: List[Tuple[str, str, float, int]] = []
    for sp in planned:
        v = sp["user_voice"]
        spd = float(sp.get("speed", 1.0))
        pit = int(sp.get("pitch", 0))
        fam = sp["family"]
        if fam == "multi_constraint_qa":
            jobs.append((sp["user_text"], v, spd, pit))
        elif fam == "dynamic_barge_in":
            jobs.append((sp["turn1_text"], v, spd, pit))
            jobs.append((sp["fallback_barge_in"], v, spd, pit))
        elif fam == "hesitation_false_pause":
            jobs.append((sp["part1"], v, spd, pit))
            jobs.append((sp["part2"], v, spd, pit))
        elif fam == "side_talk_readdress":
            jobs.append((sp["side_talk"], v, spd, pit))
            if sp.get("question"):
                jobs.append((sp["question"], v, spd, pit))
        elif fam == "long_narrative_bc":
            for cl in sp["clauses"]:
                jobs.append((cl, v, spd, pit))
            jobs.append((sp["final_question"], v, spd, pit))
        elif fam == "hard_noise_idle" and sp.get("murmur_text"):
            jobs.append((sp["murmur_text"], v, spd, pit))

    print(f"[Synth-Timing] Synthesizing {len(jobs)} cached audio segments for {len(planned)} timing episodes...", flush=True)
    timing_mp3_map = tts_client.synthesize_batch_mp3(jobs, skip_errors=True)

    episodes: List[Dict[str, Any]] = []
    for idx, sp in enumerate(planned):
        v = sp["user_voice"]
        spd = float(sp.get("speed", 1.0))
        pit = int(sp.get("pitch", 0))
        fam = sp["family"]
        req_keys: List[Tuple[str, str, float, int]] = []
        if fam == "multi_constraint_qa":
            req_keys.append((sp["user_text"], v, spd, pit))
        elif fam == "dynamic_barge_in":
            req_keys.extend([(sp["turn1_text"], v, spd, pit), (sp["fallback_barge_in"], v, spd, pit)])
        elif fam == "hesitation_false_pause":
            req_keys.extend([(sp["part1"], v, spd, pit), (sp["part2"], v, spd, pit)])
        elif fam == "side_talk_readdress":
            req_keys.append((sp["side_talk"], v, spd, pit))
            if sp.get("question"):
                req_keys.append((sp["question"], v, spd, pit))
        elif fam == "long_narrative_bc":
            req_keys.extend((cl, v, spd, pit) for cl in sp["clauses"])
            req_keys.append((sp["final_question"], v, spd, pit))
        elif fam == "hard_noise_idle" and sp.get("murmur_text"):
            req_keys.append((sp["murmur_text"], v, spd, pit))
        if any(k not in timing_mp3_map for k in req_keys):
            continue
        rng = np.random.default_rng(int(sp["seed"]))
        ep_id = f"rsi_r{round_id:02d}_t{idx+1:03d}_{fam}"
        voice = sp["user_voice"]
        spd = float(sp.get("speed", 1.0))
        pit = int(sp.get("pitch", 0))
        ndb = sp.get("noise_db")
        lead = int(rng.integers(5, 9))

        user_active: List[int] = []
        side_talk_chunks: List[int] = []
        hesitation_pause_chunks: List[int] = []
        bc_chunks: List[int] = []
        bi_events: List[Dict[str, Any]] = []
        user_transcripts: List[Dict[str, Any]] = []
        spoken_spans: List[Tuple[int, int, str]] = []

        if fam == "hesitation_false_pause":
            p1 = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(sp["part1"], voice, sample_rate=IN_SR, speed=spd, pitch=pit)))
            pause_ch = max(3, int(round(float(sp.get("pause_ms", 640)) / 160.0)))
            p2 = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(sp["part2"], voice, sample_rate=IN_SR, speed=spd, pitch=pit)))
            c1 = lead + p1.size // IN_CHUNK_SAMPLES
            c2_s = c1 + pause_ch
            c2_e = c2_s + p2.size // IN_CHUNK_SAMPLES
            tail = 34
            wav = np.concatenate([
                np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                p1,
                np.zeros(pause_ch * IN_CHUNK_SAMPLES, dtype=np.float32),
                p2,
                np.zeros(tail * IN_CHUNK_SAMPLES, dtype=np.float32),
            ])
            wav = add_room_noise_f32(wav, ndb, rng)
            n_ch = wav.size // IN_CHUNK_SAMPLES
            user_active = list(range(lead, c1)) + list(range(c2_s, c2_e))
            hesitation_pause_chunks = list(range(c1, c2_s))
            user_transcripts = [
                {"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": c1, "text": sp["part1"]},
                {"span_id": f"{ep_id}_u2", "kind": "user_speech", "start_chunk": c2_s, "end_chunk": c2_e, "text": sp["part2"]},
            ]
            # Key supervision: assistant MUST stay silent across hesitation pause [c1..c2_s] and only speak at c2_e+1!
            spoken_spans = [(c2_e + 1, min(n_ch - 5, c2_e + 22), "好的，我来具体解答一下。")]
            eval_family = "open_qa"

        elif fam == "side_talk_readdress":
            st = _pad_to_chunk_multiple(apply_off_axis_filter(
                trim_silence_f32(tts_client.synthesize_pcm_f32(sp["side_talk"], voice, sample_rate=IN_SR, speed=spd, pitch=pit)),
                atten_db=-4.0,
            ))
            st_e = lead + st.size // IN_CHUNK_SAMPLES
            pause_ch = max(4, int(round(float(sp.get("pause_ms", 800)) / 160.0)))
            q_txt = str(sp.get("question", "")).strip()
            if q_txt:
                q_pcm = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(q_txt, voice, sample_rate=IN_SR, speed=spd, pitch=pit)))
                q_s = st_e + pause_ch
                q_e = q_s + q_pcm.size // IN_CHUNK_SAMPLES
                tail = 34
                wav = np.concatenate([
                    np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                    st,
                    np.zeros(pause_ch * IN_CHUNK_SAMPLES, dtype=np.float32),
                    q_pcm,
                    np.zeros(tail * IN_CHUNK_SAMPLES, dtype=np.float32),
                ])
                wav = add_room_noise_f32(wav, ndb, rng)
                n_ch = wav.size // IN_CHUNK_SAMPLES
                side_talk_chunks = list(range(lead, st_e))
                user_active = list(range(lead, st_e)) + list(range(q_s, q_e))
                user_transcripts = [
                    {"span_id": f"{ep_id}_st", "kind": "side_talk", "start_chunk": lead, "end_chunk": st_e, "text": sp["side_talk"]},
                    {"span_id": f"{ep_id}_q", "kind": "user_speech", "start_chunk": q_s, "end_chunk": q_e, "text": q_txt},
                ]
                spoken_spans = [(q_e + 1, min(n_ch - 5, q_e + 22), "好的，这个建议很简单。")]
            else:
                tail = 24
                wav = np.concatenate([
                    np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                    st,
                    np.zeros(tail * IN_CHUNK_SAMPLES, dtype=np.float32),
                ])
                wav = add_room_noise_f32(wav, ndb, rng)
                n_ch = wav.size // IN_CHUNK_SAMPLES
                side_talk_chunks = list(range(lead, st_e))
                user_active = list(range(lead, st_e))
                user_transcripts = [
                    {"span_id": f"{ep_id}_st", "kind": "side_talk", "start_chunk": lead, "end_chunk": st_e, "text": sp["side_talk"]},
                ]
            eval_family = "side_talk"

        elif fam == "dynamic_barge_in":
            u1 = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(sp["turn1_text"], voice, sample_rate=IN_SR, speed=spd, pitch=pit)))
            u2 = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(sp["fallback_barge_in"], voice, sample_rate=IN_SR, speed=spd, pitch=pit)))
            u1_e = lead + u1.size // IN_CHUNK_SAMPLES
            gap = 22
            bi_on = u1_e + gap
            u2_e = bi_on + u2.size // IN_CHUNK_SAMPLES
            tail = 34
            wav = np.concatenate([
                np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                u1,
                np.zeros(gap * IN_CHUNK_SAMPLES, dtype=np.float32),
                u2,
                np.zeros(tail * IN_CHUNK_SAMPLES, dtype=np.float32),
            ])
            wav = add_room_noise_f32(wav, ndb, rng)
            n_ch = wav.size // IN_CHUNK_SAMPLES
            user_active = list(range(lead, u1_e)) + list(range(bi_on, u2_e))
            user_transcripts = [
                {"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": u1_e, "text": sp["turn1_text"]},
                {"span_id": f"{ep_id}_u2", "kind": "user_speech", "start_chunk": bi_on, "end_chunk": u2_e, "text": sp["fallback_barge_in"]},
            ]
            spoken_spans = [
                (u1_e + 1, bi_on + 1, "可以按这个思路来安排。"),
                (u2_e + 1, min(n_ch - 5, u2_e + 22), "明白，换成你刚说的条件。"),
            ]
            bi_events = [{"event_id": f"{ep_id}_bi", "onset_chunk": bi_on, "yield_chunk": bi_on + 2, "pivot_start_chunk": u2_e + 1}]
            eval_family = "barge_in"

        elif fam == "long_narrative_bc":
            pieces = [np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32)]
            cur = lead
            for idx_c, cl in enumerate(sp["clauses"]):
                cp = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(cl, voice, sample_rate=IN_SR, speed=spd, pitch=pit)))
                clen = cp.size // IN_CHUNK_SAMPLES
                user_active.extend(range(cur, cur + clen))
                user_transcripts.append({"span_id": f"{ep_id}_c{idx_c+1}", "kind": "user_speech", "start_chunk": cur, "end_chunk": cur + clen, "text": cl})
                pieces.append(cp)
                cur += clen
                g = 2 if ((idx + idx_c) % 2 == 1) else 3
                # Exact 2-chunk backchannel target across both 2-chunk (320 ms) and 3-chunk (480 ms) mid-narrative pauses
                bc_chunks.extend([cur, cur + 1])
                pieces.append(np.zeros(g * IN_CHUNK_SAMPLES, dtype=np.float32))
                cur += g
            fq = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(sp["final_question"], voice, sample_rate=IN_SR, speed=spd, pitch=pit)))
            flen = fq.size // IN_CHUNK_SAMPLES
            user_active.extend(range(cur, cur + flen))
            user_transcripts.append({"span_id": f"{ep_id}_fq", "kind": "user_speech", "start_chunk": cur, "end_chunk": cur + flen, "text": sp["final_question"]})
            pieces.append(fq)
            cur += flen
            pieces.append(np.zeros(34 * IN_CHUNK_SAMPLES, dtype=np.float32))
            wav = add_room_noise_f32(np.concatenate(pieces), ndb, rng)
            n_ch = wav.size // IN_CHUNK_SAMPLES
            spoken_spans = [(cur + 1, min(n_ch - 5, cur + 22), "嗯，这样处理很合适。")]
            eval_family = "backchannel"

        elif fam == "hard_noise_idle":
            n_ch = int(rng.integers(50, 68))
            mode = sp.get("mode", "cough")
            if mode == "distant_murmur" and sp.get("murmur_text"):
                mr = trim_silence_f32(tts_client.synthesize_pcm_f32(sp["murmur_text"], voice, sample_rate=IN_SR, speed=spd, pitch=pit))
                mq = apply_off_axis_filter(apply_off_axis_filter(mr, atten_db=-10.0), atten_db=-6.0)
                base = np.zeros(n_ch * IN_CHUNK_SAMPLES, dtype=np.float32)
                pos = min(base.size - 1, int(2.0 * IN_SR))
                end = min(base.size, pos + mq.size)
                base[pos:end] += mq[: end - pos]
            elif mode == "cough":
                base = synth_transient_cough_or_rustle(n_ch * 0.16, IN_SR, rng)
            else:
                base = np.zeros(n_ch * IN_CHUNK_SAMPLES, dtype=np.float32)
            wav = add_room_noise_f32(base, ndb if ndb is not None else -52.0, rng)
            eval_family = "idle_wait"

        else:  # multi_constraint_qa -> open_qa timing
            u = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(sp["user_text"], voice, sample_rate=IN_SR, speed=spd, pitch=pit)))
            u_e = lead + u.size // IN_CHUNK_SAMPLES
            wav = np.concatenate([
                np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                u,
                np.zeros(34 * IN_CHUNK_SAMPLES, dtype=np.float32),
            ])
            wav = add_room_noise_f32(wav, ndb, rng)
            n_ch = wav.size // IN_CHUNK_SAMPLES
            user_active = list(range(lead, u_e))
            user_transcripts = [{"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": lead, "end_chunk": u_e, "text": sp["user_text"]}]
            spoken_spans = [(u_e + 1, min(n_ch - 5, u_e + 22), "好的，可以这样安排。")]
            eval_family = "open_qa"

        wav_rel = f"wavs/{ep_id}.wav"
        write_pcm_f32_wav(out_dir / wav_rel, wav, IN_SR)

        # Build chunk array expected by train_p1a_gates.parse_episode_turns
        spoken_by_c: Dict[int, str] = {}
        for s0, s1, stxt in spoken_spans:
            for c in range(max(0, s0), min(n_ch, s1 + 1)):
                spoken_by_c[c] = stxt if c == s0 else ""
        bc_set = {c for c in bc_chunks if 0 <= c < n_ch and c not in spoken_by_c}

        dummy_frames = [{"codes": [0] * 12}, {"codes": [0] * 12}]
        chunks_out = []
        for c in range(n_ch):
            if c in spoken_by_c:
                out_obj = {"audio": {"kind": "spoken", "frames": dummy_frames}, "spoken_text": spoken_by_c[c]}
            elif c in bc_set:
                out_obj = {"audio": {"kind": "spoken", "frames": dummy_frames}, "spoken_text": "嗯"}
            else:
                out_obj = {"audio": {"kind": "silent"}, "spoken_text": ""}
            chunks_out.append({
                "chunk_index": c,
                "timestamp_ms": c * 160,
                "input": {"audio_in_tokens": [0, 0]},
                "output": out_obj,
            })

        episodes.append({
            "episode_id": ep_id,
            "split": "train",
            "family": eval_family,
            "rsi_family": fam,
            "user_voice": f"minimax_{voice}",
            "assistant_voice": f"minimax_{ASSISTANT_VOICE}",
            "audio_in_wav": wav_rel,
            "annotations": {
                "user_active_chunks": sorted(set(user_active)),
                "user_transcripts": user_transcripts,
                "side_talk_chunks": sorted(set(side_talk_chunks)),
                "hesitation_pause_chunks": sorted(set(hesitation_pause_chunks)),
                "backchannel_chunk_indices": sorted(bc_set),
                "multi_events": {"barge_ins": bi_events, "delegations": [], "partials": [], "finals": []},
                "barge_in_onset_chunk": bi_events[0]["onset_chunk"] if bi_events else None,
                "assistant_yield_chunk": bi_events[0]["yield_chunk"] if bi_events else None,
            },
            "chunks": chunks_out,
        })

    assert_zero_leakage(episodes, context="synth_timing_episodes", allow_val_voices=False, extra_forbidden_norms=forbidden)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    meta = {
        "round_id": round_id,
        "count": len(episodes),
        "jsonl_path": str(jsonl_path),
        "dataset_dir": str(out_dir),
        "family_counts": {f: sum(1 for e in episodes if e["rsi_family"] == f) for f in sorted({e["rsi_family"] for e in episodes})},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "tts_stats": dict(tts_client.stats),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta
