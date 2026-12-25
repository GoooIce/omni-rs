#!/usr/bin/env python3
"""Synthesize & compile the 291-clip scaled multi-voice MiniMax full-duplex corpus (V10).

Adds 200 brand-new colloquial Chinese duplex scripts (`N101`–`N300`, 100% train split) on top of
the existing 91 pure MiniMax train episodes (`v9_minimax_fresh_benchmark/dataset/train_v9_pure.jsonl`)
for 291 train episodes total + frozen 20-clip unseen-voice `val.jsonl`:
  - `open_qa`:     +60 (`N101`–`N160`) -> 75 total (34 ultra-short 6–15 char single-turn E09-style
                   everyday questions + 26 compact 2-turn Q&As across home/digital/health/food/
                   travel/finance/office/study/car/pets).
  - `barge_in`:    +50 (`N161`–`N210`) -> 76 total (10 correction, 10 hurry_skip, 10 topic_switch,
                   10 negation, 10 double_barge; 240–310 ms overlap, 15 ms soft cutoff, no `。` on cut).
  - `backchannel`: +40 (`N211`–`N250`) -> 60 total (3–4 crisp user sentences + 2 breath-gap short
                   backchannels + content-grounded concrete summary).
  - `side_talk`:   +35 (`N251`–`N285`) -> 55 total (17 pure side-talk + 18 side-talk then ask
                   assistant; -4 dB off-axis low-pass filter on side-talk, assistant 100% silent).
  - `idle_wait`:   +15 (`N286`–`N300`) -> 25 total (~8.6%; all 6 room noise floors `-inf`..-46 dBFS,
                   indoor micro-ambience & hesitant self-mutter; assistant 100% digital silence).

Strict 3-way zero-leakage guarantees:
  - Frozen OOD `E01–E10` voices (`Wise_Woman`, `Friendly_Person`) and `val.jsonl` 4 user voices
    (`male-qn-daxuesheng`, `female-chengshu`, `Chinese (Mandarin)_Gentleman`,
    `Chinese (Mandarin)_Warm_Bestie`) are hard-banned from `train`.
  - Uses 20 verified disjoint Chinese user voices + `speed in {0.92, 1.0, 1.08}` + `pitch in {-1, 0, +1}`;
    assistant voice stays clean consistent `Calm_Woman`.
  - Reuses existing `tts_cache/` from batch1 & v8, writes new segments to
    `artifacts/lfm3_duplex/minimax_v10_scale/tts_cache/` with concurrency <= 3 & exponential backoff.
  - Runs `evaluate_clip_qc` (0 blockers), real 12.5 Hz `LiquidCodec` compilation in an isolated
    staging `StudioProject` (NEVER touches `duplex-corpus/`), and 3-way `leakage_audit.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DUPLEX_STUDIO_DIR = REPO_ROOT / "duplex-studio"
EXPERIMENTS_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
for _p in (str(DUPLEX_STUDIO_DIR), str(EXPERIMENTS_DUPLEX_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from duplex_studio.audio import estimate_recording_acoustics, read_wav_channels_f32  # noqa: E402
from duplex_studio.compiler import (  # noqa: E402
    DEFAULT_LFM3_MODEL_DIR,
    compile_clip_to_episode,
    evaluate_clip_qc,
)
from duplex_studio.schema import (  # noqa: E402
    DuplexClip,
    SourceRecording,
    StudioProject,
    file_sha256,
    sanitize_slug,
)

import contract as C  # noqa: E402
import synth_minimax_batch as SMB  # noqa: E402
import synth_minimax_v8_corpus as V8S  # noqa: E402

SAMPLE_RATE = 24_000
DEFAULT_ENDPOINT = "http://127.0.0.1:3425/v1/audio/speech"
DEFAULT_MODEL = "minimax-design/speech-2.8-hd"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v10_scale"
DEFAULT_V9_PURE_DATASET_DIR = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "v9_minimax_fresh_benchmark" / "dataset"
)
DEFAULT_V8_DIR = REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v8_multivoice"
DEFAULT_LEGACY_CACHE_DIRS: Tuple[Path, ...] = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_v8_multivoice" / "tts_cache",
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_synth" / "tts_cache",
)
DEFAULT_E01_E10_TEST_JSONL = (
    REPO_ROOT / "artifacts" / "lfm3_duplex" / "minimax_batch1_eval_e01_e10" / "test.jsonl"
)

# ---------------------------------------------------------------------------
# Strictly disjoint speaker pools (train ∩ val ∩ E01–E10 == ∅)
# ---------------------------------------------------------------------------

FORBIDDEN_OOD_VOICES: Tuple[str, ...] = ("Wise_Woman", "Friendly_Person")
VAL_USER_VOICES: Tuple[str, ...] = (
    "male-qn-daxuesheng",
    "female-chengshu",
    "Chinese (Mandarin)_Gentleman",
    "Chinese (Mandarin)_Warm_Bestie",
)
ASSISTANT_VOICE = "Calm_Woman"

# 20 verified natural Mandarin Chinese user voices (10M + 10F), 100% disjoint from OOD/Val/Assistant
TRAIN_USER_VOICES_V10: Tuple[str, ...] = (
    # 10 Male
    "Casual_Guy",
    "Deep_Voice_Man",
    "male-qn-qingse",
    "male-qn-jingying",
    "male-qn-badao",
    "Patient_Man",
    "Decent_Boy",
    "Chinese (Mandarin)_Reliable_Executive",
    "Chinese (Mandarin)_Sincere_Adult",
    "Chinese (Mandarin)_Southern_Young_Man",
    # 10 Female
    "Lively_Girl",
    "female-shaonv",
    "female-yujie",
    "female-tianmei",
    "Chinese (Mandarin)_Mature_Woman",
    "Chinese (Mandarin)_Sweet_Lady",
    "Chinese (Mandarin)_Crisp_Girl",
    "Chinese (Mandarin)_Warm_Girl",
    "Chinese (Mandarin)_IntellectualGirl",
    "Chinese (Mandarin)_Kind-hearted_Antie",
)

assert not (set(TRAIN_USER_VOICES_V10) & set(FORBIDDEN_OOD_VOICES))
assert not (set(TRAIN_USER_VOICES_V10) & set(VAL_USER_VOICES))
assert ASSISTANT_VOICE not in set(TRAIN_USER_VOICES_V10)

SPEED_POOL_V10: Tuple[float, ...] = (0.92, 1.0, 1.08)
PITCH_POOL_V10: Tuple[int, ...] = (-1, 0, 1)
NOISE_FLOOR_LEVELS_DB: Tuple[Optional[float], ...] = (None, -68.0, -62.0, -58.0, -52.0, -46.0)


def _mk_steps(raw_steps: Sequence[Tuple[Any, ...]]) -> List[V8S.V8Step]:
    out: List[V8S.V8Step] = []
    for item in raw_steps:
        if item[0] == "pause":
            out.append(V8S.V8Step(role="pause", kind="pause", pause_ms=int(item[1])))
        else:
            role, kind, text, trunc = item
            out.append(V8S.V8Step(role=role, kind=kind, text=text, truncated=bool(trunc)))
    return out


# ---------------------------------------------------------------------------
# 200 Brand-New Colloquial Chinese Duplex Scripts (N101–N300)
# Zero topic overlap with T01–T20, N001–N100, or E01–E10.
# ---------------------------------------------------------------------------

def _build_open_qa_defs() -> List[Dict[str, Any]]:
    """60 open_qa clips (N101–N160): 34 ultra-short single-turn (6–15 chars) + 26 compact 2-turn."""
    # --- Part A: 34 ultra-short single-sentence everyday questions (6–15 chars, E09-style) ---
    short_1turn = [
        ("N101", "羽绒服机洗注意事项", "羽绒服能直接机洗吗？",
         "看水洗标允许机洗的话，拉好拉链套洗衣袋，选轻柔档用中性洗液，千万别用强力脱水，洗完平铺阴干再拍松。"),
        ("N102", "鸡蛋进冰箱前是否清洗", "鸡蛋放冰箱前要洗吗？",
         "千万别提前水洗，蛋壳外面那层保护膜洗掉反而容易进细菌，用干纸巾擦掉表面脏东西，大头朝上冷藏能放三周。"),
        ("N103", "蓝牙耳机掉水里应急", "无线耳机掉水里咋办？",
         "立刻捞出来擦干千万别急着塞回充电仓，也别拿吹风机热风吹，放进装了干燥剂的密封袋里静置二十四小时再试。"),
        ("N104", "家用路由器摆放位置", "路由器放哪儿信号最好？",
         "尽量摆在客厅中间偏高无遮挡的柜子上，离微波炉、鱼缸和金属弱电箱远一点，天线垂直竖着覆盖全屋最稳。"),
        ("N105", "牛油果快速催熟方法", "青牛油果怎么催熟最快？",
         "把它跟熟香蕉或苹果装进同一个牛皮纸袋里扎紧口，常温放一两天，乙烯气体一催，捏起来微微软就能切开吃了。"),
        ("N106", "护照到期换发办理点", "护照快过期去哪儿换？",
         "直接在微信小程序搜移民局预约，带身份证和旧护照去任意出入境大厅就能办，现在全国通办，一般七个工作日出证。"),
        ("N107", "空调滤网清洗周期", "空调滤网多久洗一次？",
         "夏天高频开机的话每两周拆下来冲一次，平时换季启用前必须洗一遍，软毛刷配清水冲净晾干装回，省电还没异味。"),
        ("N108", "新买木砧板开板养护", "新买的木砧板咋开板？",
         "先用温水洗净擦干，两面抹一层食用油静置一夜让木头吸透，以后每次切完肉先用冷水冲别直接烫，能防开裂。"),
        ("N109", "盒装牛奶微波炉加热", "纸盒牛奶能微波炉热吗？",
         "利乐砖纸盒内层带铝箔绝对不能直接进微波炉，容易打火花，倒进陶瓷杯或耐热玻璃杯里中高火转四十秒就行。"),
        ("N110", "手动牙刷更换频率", "牙刷一般多久换一次？",
         "正常两到三个月就得换，如果刷毛提前炸开外翻，或者刚得过感冒口腔溃疡，建议立刻换新的，免得细菌反复滋生。"),
        ("N111", "眼镜片油污正确洗法", "眼镜片全是油怎么洗？",
         "先拿流动冷水冲掉浮灰，滴半滴洗洁精在镜片两面轻揉，冲干净后用柔软面巾纸单向吸干水分，别干擦伤镀膜。"),
        ("N112", "电水壶水垢清理技巧", "电水壶底全是水垢咋办？",
         "倒两勺食品级柠檬酸或者半碗白醋加水没过水垢，烧开后静置半小时倒掉，清水再涮两遍就亮得跟新买的一样。"),
        ("N113", "切辣椒手辣应急缓解", "切完小米辣手火辣辣咋办？",
         "辣椒素不溶于水光冲没用，先拿食用油或者酒精棉片反复搓一分钟把辣素溶解掉，再用洗手液洗净马上舒服很多。"),
        ("N114", "隔夜米饭炒散小窍门", "隔夜饭怎么炒粒粒分明？",
         "冷藏过的米饭提前淋一勺食用油或者拌半个蛋黄抓散，热锅凉油中大火快翻，水分收干颗粒自然根根分明不粘锅。"),
        ("N115", "羊毛衫缩水补救办法", "羊毛衫洗缩水还能救吗？",
         "温水里化开两盖护发素把衣服泡二十分钟让纤维软化，轻轻捞出压干水分，趁湿往四周拉平回原尺寸平铺阴干就行。"),
        ("N116", "快递单号查不到物流", "快递单号三天不动咋办？",
         "多半是商家只打了电子面单还没真正交给揽收员，直接找店铺客服催发并截图留证，超过四十八小时平台就能赔付。"),
        ("N117", "笔记本电池鼓包处理", "笔记本电池鼓包还能用吗？",
         "绝对不能继续插电用，锂电池鼓包有漏液起火风险，立刻关机断电联系售后拆换电池，千万别自己拿尖东西扎破。"),
        ("N118", "发芽土豆能否削掉吃", "土豆发芽了挖掉能吃吗？",
         "最好直接扔掉别省这点钱，土豆发芽变绿会产生大量龙葵素，毒素不只在芽眼，周围果肉也渗透了，高温都煮不散。"),
        ("N119", "汽车雨刮器异响排查", "雨刮器刮玻璃嘎吱响咋办？",
         "先拿湿布配洗洁精把前挡油膜和胶条擦干净，如果胶条已经发硬开裂就直接换一对无骨胶条，几十块钱几分钟装好。"),
        ("N120", "不锈钢锅粘锅开锅法", "不锈钢锅煎蛋老粘锅咋办？",
         "关键是热锅测试，干锅中火烧到滴一滴水进去变成水珠四处滚而不汽化，再倒油转中小火下蛋，瞬间达成物理不粘。"),
        ("N121", "新买皮鞋磨脚后跟", "新皮鞋磨脚后跟有啥招？",
         "吹风机热风对着鞋帮磨脚处吹半分钟软化皮质，趁热涂一层厚护手霜或蜡烛，再贴个硅胶后跟贴穿两天就服帖了。"),
        ("N122", "家里跳闸复位顺序", "空气开关跳闸推不上去？",
         "先看漏电保护那个蓝色小方钮是不是弹出来了，必须先把它按回去，再把总闸先拉到底听见咔哒一声，才能顺利往上推。"),
        ("N123", "猫砂盆放置选址建议", "猫砂盆放卫生间好不好？",
         "通风干燥的话可以，但要离花洒远点防猫砂受潮结块，还得留着门缝方便猫随时进出，并且千万别紧挨着饭盆水碗放。"),
        ("N124", "手机充电口积灰清理", "手机充电线插不紧咋办？",
         "多半是接口底部压实了一层裤兜棉絮，关机后拿牙签削细或者塑料取卡针轻轻挑出来，千万别用金属针硬捅伤触点。"),
        ("N125", "绿萝叶子发黄排查", "绿萝老发黄叶子是缺水吗？",
         "恰恰相反，室内绿萝黄叶八成是浇水太勤闷根了，用手指插进土里两厘米摸着干透再浇，把黄叶剪掉放散射光处缓一周。"),
        ("N126", "红酒开瓶没喝完保存", "红酒开了喝不完咋存？",
         "塞回原木塞尽量把瓶子竖着放进冰箱冷藏，低温能减慢氧化，普通餐酒三到五天内风味还行，超过一周就只能拿来炖肉了。"),
        ("N127", "微波炉去异味妙招", "微波炉里一股鱼腥味咋去？",
         "大碗里倒半碗清水挤半个柠檬进去，高火叮三分钟先别开门，让柠檬蒸汽闷五分钟再拿湿抹布一擦，油垢异味全没了。"),
        ("N128", "高铁误车改签规则", "赶不上高铁票会作废吗？",
         "不会直接作废，发车后当天二十四点前还能免费改签一次当日其他有票车次，改签后如果再退票会按阶梯收手续费。"),
        ("N129", "隐形眼镜滑片取法", "隐形眼镜滑到眼白咋取？",
         "先别慌也别揉眼，滴两滴人工泪液润滑，闭眼隔着眼皮轻轻按住镜片位置，再对着镜子把眼球往反方向转就能归位取出。"),
        ("N130", "冷冻肉快速解冻方式", "冻肉怎么化冻快又新鲜？",
         "千万别直接热水泡，把肉装进密封袋挤出空气浸在冷水里，或者夹在两口铝锅锅底中间导热，二十分钟就能切动还不流血水。"),
        ("N131", "羽绒被收纳避坑要点", "羽绒被能用真空袋抽扁吗？",
         "尽量别抽真空压缩，羽绒梗被死压一整个夏天容易折断结块，失去蓬松度就不保暖了，放进透气棉布袋松松收进柜顶最好。"),
        ("N132", "保温杯装牛奶风险", "保温杯能装热牛奶带走吗？",
         "短时间两小时内喝完没问题，千万别闷一整天，温热密闭环境特别适合细菌繁殖，牛奶容易变质发酸，奶垢还极难洗掉。"),
        ("N133", "电动车冬天续航掉电", "电车冬天续航缩水咋省电？",
         "上车优先开座椅加热和方向盘加热，比全程大风量开暖风省电一半，胎压打到标准上限，出发前连着充电桩提前预热电池。"),
        ("N134", "身份证消磁补办须知", "身份证读不出芯片咋办？",
         "芯片损坏只能重新补办，带上户口本或驾驶证去就近派出所户籍窗口拍照申领，急着用顺手办一张临时身份证当天就能拿。"),
    ]

    # --- Part B: 26 compact 2-turn Q&As across high-frequency everyday domains ---
    two_turn = [
        ("N135", "两轮家用净水器滤芯更换问答",
         "家用反渗透净水器，前置滤芯和RO膜一般隔多久换？",
         "前置PP棉和活性炭一般六到十二个月换一次，核心RO膜耐用些，水质正常的话两到三年换一根就行。",
         "怎么判断RO膜是不是真的该换了？",
         "拿TDS笔测纯水出水值，平时十几突然涨到五十以上，或者出水量明显变细，就说明RO膜该换了。"),
        ("N136", "两轮社保断缴影响与续缴问答",
         "辞职空窗期社保断缴两个月，医保马上就不能用了吗？",
         "医保断缴次月就会暂停统筹报销，不过医保卡个人账户里剩下的余额去药店买药、看门诊还是照样能刷的。",
         "那我不想断的话个人怎么续上？",
         "本地户籍或者有居住证都能直接在税务小程序办灵活就业参保，自己交养老和医保，找到新单位再停掉就行。"),
        ("N137", "两轮空气炸锅烤红薯火候问答",
         "空气炸锅烤红薯设多少度烤多久能流蜜？",
         "选细长一点的蜜薯洗净擦干，不用包锡纸，直接二百度烤三十五分钟，中间二十分钟翻一次面。",
         "如果红薯特别粗，怎么看里面熟透没？",
         "拿一根筷子往最粗的地方扎进去，能轻松一捅到底没硬芯就是熟透了，烤好别急着拿，余温闷五分钟更甜。"),
        ("N138", "两轮家用打印机防堵头问答",
         "给孩子打印作业，喷墨和激光打印机选哪种省心？",
         "如果只是打黑白试卷偶尔一两周不用，黑白激光最省心，碳粉放半年都不堵头；必须打彩色照片再选墨仓式喷墨。",
         "墨仓式喷墨怕堵头的话平时咋维护？",
         "每周至少通电打一张带四色的测试页让喷头动一动，千万别频繁拔电源线，待机状态下机器会自动保护喷头。"),
        ("N139", "两轮定期存款提前支取利息问答",
         "银行三年定期存了一年半急用钱取出来，利息咋算？",
         "全部提前支取的话，所有本金都只能按支取当天银行挂牌的活期利率算，之前存了一年半的定期利息基本全损失了。",
         "如果我只用里面三分之一的钱呢？",
         "那就办部分提前支取，只要留下的余额不低于起存点，取走的那部分按活期算，剩下的三分之二照样按原三年定期利率计息。"),
        ("N140", "两轮羽毛球拍磅数选择问答",
         "业余打羽毛球拉线，选二十四磅还是二十六磅好打？",
         "刚开始规律打球选二十三到二十四磅最舒服，拍面弹性大、甜区宽，借力轻松还不容易震伤手腕。",
         "那什么时候适合往上加到二十六磅？",
         "等你正手高远球能轻松打到底线、发力动作定型了再加到二十六磅，控球落点会精准很多，但容错率也会变低。"),
        ("N141", "两轮厨房下水道防堵养护问答",
         "厨房洗菜池下水越来越慢，倒开水管用吗？",
         "如果是轻度油垢，倒滚水配洗洁精能缓一点，但PVC塑料软管怕超过八十度开水烫变形，最好用六十度热水冲。",
         "那彻底疏通油块买啥疏通剂靠谱？",
         "买含过碳酸钠或氢氧化钠的管道疏通颗粒，睡前倒一盖配温水静置两小时再大水冲，平时一定要装细网过滤篮拦菜渣。"),
        ("N142", "两轮体检空腹抽血喝水问答",
         "明早八点体检抽血，口渴的话能喝点白开水吗？",
         "可以喝几小口温白开水润嗓子，总量别超过一百毫升，不会稀释血液指标，但茶、咖啡、牛奶和带甜味的饮料绝对不行。",
         "平时早上吃的降压药要不要停？",
         "降压药千万别擅自停，按平时时间用一小口白开水吞服就行，降糖药因为没吃早饭容易低血糖，要带到医院抽完血再吃。"),
        ("N143", "两轮家用灭火器配置与过期问答",
         "家里厨房备个灭火器，买干粉的还是水基的好？",
         "家庭用优先选水基型灭火器，喷出来是细雾不呛人也好清理，油锅、电器和纸箱起火都能灭，比干粉环保得多。",
         "买回来怎么看压力正不正常、过没过期？",
         "看瓶口压力表指针停在绿色区就正常，掉进红区就是漏压失效了；水基型瓶体报废期一般六年，到期直接换新。"),
        ("N144", "两轮机械键盘轴体静音选择问答",
         "在开放办公室用机械键盘，选哪种轴体不吵同事？",
         "直接选静音红轴或者静音茶轴，带硅胶消音垫的款式打字声音比笔记本自带键盘还轻，千万避开青轴和脆响提前段落轴。",
         "茶轴和红轴手感差在哪儿？",
         "红轴直上直下毫无阻挡，长时间码字手指最轻松；茶轴按下去中间有一点轻微的确认顿挫感，不容易误触。"),
        ("N145", "两轮装修后测甲醛靠谱方法问答",
         "新房刚刷完漆通风三个月，网上几十块的甲醛检测仪准吗？",
         "几十块那种手持电子仪基本不准，对酒精、香水和湿度都会乱跳，最多当个参考，真要住人还是找带CMA资质的机构上门采气。",
         "采样前门窗需要关多久才符合国标？",
         "按现行住宅标准需要密闭门窗十二小时，室内温度保持在二十度以上，抽屉衣柜全部打开，测出来的数值才真实有效。"),
        ("N146", "两轮电动车充电器混用风险问答",
         "同品牌两辆电动车，充电器接口一样能混着用吗？",
         "千万不能只看接口就混插，先核对充电器背面标称电压和电池组一致，比如四十八伏和六十伏混充轻则鼓包重则起火。",
         "如果电压一样但电流一大一小呢？",
         "小电流充大电池只是时间拉长问题不大，大电流强充小容量电池会发热严重缩短寿命，尽量还是专车专用最稳妥。"),
        ("N147", "两轮自驾高原防高反准备问答",
         "第一次自驾去川西海拔四千米，红景天要提前吃吗？",
         "临床证据显示红景天预防高反效果有限，真正管用的是前两天放慢节奏别剧烈跑跳，到了头一晚尽量别洗头洗澡着凉。",
         "车上备便携氧气瓶够不够应急？",
         "备几罐医用氧气瓶加上布洛芬和葡萄糖口服液，头疼轻微喘气吸几口就能缓过来，如果嘴唇发紫或持续呕吐必须立刻往低海拔撤。"),
        ("N148", "两轮家用咖啡豆保存避坑问答",
         "买了一斤现烘咖啡豆，放冰箱冷冻能锁鲜吗？",
         "如果是分成一周小包装抽真空密封冻着没问题，但千万别整袋每天从冰箱拿进拿出，温差结露会让豆子受潮发霉跑味。",
         "常温保存的话单向排气阀袋子够用吗？",
         "够用，每次倒完豆子把袋里多余空气挤出去拉紧密封条，塞进阴凉避光的柜子里，开封后一个月内喝完风味最好。"),
        ("N149", "两轮公积金提取租房条件问答",
         "在工作城市没有买房，公积金能取出来交房租吗？",
         "可以，只要连续足额缴存满三个月且本人和配偶在当地名下无房，直接在城市政务App或公积金小程序在线就能申请。",
         "需要房东配合提供租房合同和发票吗？",
         "多数城市走无备案定额提取根本不需要合同发票，系统自动核验无房记录，几分钟提交完一两个工作日就打到银行卡里。"),
        ("N150", "两轮家用血压计测量姿势问答",
         "在家测血压，左手准还是右手准，早上什么时候测最好？",
         "第一次测把左右手都量一遍，以后固定测数值偏高的那只手；时间选早上起床排尿后、吃早饭和吃药前静坐五分钟再测。",
         "绑袖带的时候有啥容易忽略的细节？",
         "袖带下缘离肘窝两厘米，松紧能塞进一根手指，手臂平放桌面让袖带跟心脏齐平，测量时别翘二郎腿也别说话。"),
        ("N151", "两轮洗碗机耗材精简问答",
         "刚装了嵌入式洗碗机，软水盐、亮碟剂和洗碗块都得买吗？",
         "北方水质硬的话软水盐必须加，能防机器结水垢和玻璃杯发白；如果买多效合一洗碗凝珠，里面自带光亮成分，亮碟剂可以先省掉。",
         "那碗盘放进去之前用不用先用水冲一遍？",
         "不用费水冲，把大块骨头、菜叶和干结米粒刮进垃圾桶就行，留点薄油污反而能让洗碗粉里的酶更好发挥去污作用。"),
        ("N152", "两轮笔记本外接显示器线材问答",
         "笔记本接4K六十赫兹显示器，HDMI线和Type-C线选哪个？",
         "如果显示器带全功能Type-C接口且支持反向供电，优先用一根C口线搞定画面传输加充电，桌面整洁还省掉原装电源适配器。",
         "那买Type-C线是不是随便一根充电线就行？",
         "绝对不行，普通手机充电线只有USB2.0速率传不了视频，必须买标明支持视频输出、十G以上速率或者雷电协议的全功能数据线。"),
        ("N153", "两轮儿童退烧物理降温问答",
         "小孩发烧三十八度五精神还行，需要马上吃退烧药吗？",
         "体温不是唯一标准，孩子能玩能喝水的话先少穿盖散热、多喝温水观察就行；如果难受哭闹或烧到三十九度以上再按体重喂药。",
         "用酒精擦手心脚心退烧靠不靠谱？",
         "千万别用酒精擦拭，儿童皮肤薄很容易吸收酒精导致中毒，温水毛巾擦擦额头颈部或者洗个温水澡舒服很多。"),
        ("N154", "两轮汽车保养机油标号问答",
         "汽车保养手册写0W-20机油，修理厂推荐换5W-30行不行？",
         "日系和新款涡轮增压发动机油道很细，优先严格按手册用0W-20，盲目加高粘度会导致冷启动润滑变慢、油耗升高。",
         "全合成机油是不是一定得五千公里就换？",
         "不用那么勤，真全合成机油正常城市通勤八千到一万公里或者一年换一次完全够用，除非天天短途堵车或者长期跑工地灰大。"),
        ("N155", "两轮居家健身哑铃重量选择问答",
         "男生在家练上肢，买固定重量的还是可调节哑铃划算？",
         "家用优先选快调哑铃，练肩膀侧平举可能只要六公斤，练卧推和划船又需要十五公斤以上，一对快调能省下一整排架子的地方。",
         "单只选多大上限比较不容易闲置？",
         "新手选单只上限二十到二十四公斤的足够用两三年，既能覆盖循序渐进加重量，手柄长度也不会太笨重挡动作。"),
        ("N156", "两轮二手手机验机核心步骤问答",
         "同城面交买二手手机，现场最关键要查哪几项？",
         "第一查序列号确认没在保修外私修且无网络锁，第二退出原机主账号并现场还原出厂设置激活，防止买到隐藏ID锁机器。",
         "屏幕是不是原装怎么肉眼快速看出来？",
         "打开纯白和纯灰图片看边缘有没有发绿或漏光，顺手测试原彩显示和自动亮度开关，再用拨号盘或手电筒验下听筒和摄像头对焦。"),
        ("N157", "两轮家用投影仪亮度流明问答",
         "卧室晚上关灯看电影，买投影仪多少CVIA流明够用？",
         "全黑卧室五百到八百CVIA流明就很清晰舒适，太亮反而刺眼；要是客厅白天不拉窗帘想看清，至少得两千流明以上。",
         "直接投大白墙和买幕布差别大吗？",
         "墙面平整刷哑光白漆的话直接投完全够看，没必要急着花钱买幕布；如果墙面发黄反光或者有墙布纹理，再配一块抗光幕。"),
        ("N158", "两轮护照签证照片穿着规范问答",
         "自己在家拍白底签证证件照，穿什么颜色衣服不踩雷？",
         "穿深蓝、深灰或黑色带领上衣最稳妥，千万别穿白色浅灰跟背景融在一起，也不要穿高领毛衣遮住脖子线条。",
         "平时戴近视眼镜拍照需要摘下来吗？",
         "现在绝大多数国家的签证和护照照片都明确禁止戴眼镜，哪怕是无反光镜片也容易被打回，直接摘掉露出双耳和眉毛最保险。"),
        ("N159", "两轮茶叶分类存放容器问答",
         "绿茶和老白茶分别放哪儿存不容易变味？",
         "绿茶怕高温氧化，必须抽掉空气密封放冰箱冷冻或零度保鲜层，跟海鲜葱蒜彻底隔开；老白茶常温避光干燥存放就能越陈越香。",
         "刚从冰箱拿出来的绿茶能直接开袋泡吗？",
         "最好在室温下先静置半小时等茶叶回温再拆封，不然冷茶叶遇到热空气表面瞬间凝出水珠，整罐茶很快就会受潮发闷。"),
        ("N160", "两轮宠物狗体内外驱虫周期问答",
         "小狗每天下楼草坪遛弯，体内和体外驱虫多久做一次？",
         "常去草丛的话体外驱虫每月一次不能省，重点防蜱虫和跳蚤；体内驱虫幼犬每月一次，成年后每三个月喂一次广谱驱虫药就行。",
         "滴完体外驱虫滴剂隔几天能给它洗澡？",
         "前后至少间隔四十八小时别洗澡，因为滴剂靠皮肤油脂扩散到全身，刚洗完澡没油脂或者滴完立刻冲掉都会让药效大打折扣。"),
    ]

    defs: List[Dict[str, Any]] = []
    for cid, title, q, a in short_1turn:
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "open_qa",
                "split": "train",
                "subtype": "short_one_turn",
                "steps": _mk_steps([
                    ("user", "user_speech", q, False),
                    ("assistant", "speech", a, False),
                ]),
            }
        )
    for cid, title, q1, a1, q2, a2 in two_turn:
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "open_qa",
                "split": "train",
                "subtype": "two_turn",
                "steps": _mk_steps([
                    ("user", "user_speech", q1, False),
                    ("assistant", "speech", a1, False),
                    ("user", "user_speech", q2, False),
                    ("assistant", "speech", a2, False),
                ]),
            }
        )
    assert len(defs) == 60
    return defs


def _build_barge_in_defs() -> List[Dict[str, Any]]:
    """50 barge_in clips (N161–N210): 10 each of correction, hurry_skip, topic_switch, negation, double_barge."""
    raw = [
        # --- Correction (10: N161–N170) ---
        ("N161", "纠错改机票改签出发城市", "correction", [
            ("user", "user_speech", "帮我记个出差行程，下周三上午十点从杭州萧山飞北京大兴。", False),
            ("assistant", "speech", "记下了，下周三上午十点杭州萧山飞往北京大兴的航班，提前两小时提醒你出发", True),
            ("user", "user_speech", "说错了，是降落首都机场，不是大兴，去海淀开会近得多。", False),
            ("assistant", "speech", "已改成下周三上午十点杭州萧山飞北京首都机场，早上八点提醒你动身。", False),
        ]),
        ("N162", "纠错改洗牙预约诊所分院", "correction", [
            ("user", "user_speech", "提醒我周六上午九点半去中山公园那家口腔诊所洗牙。", False),
            ("assistant", "speech", "定好了，周六上午九点半中山公园口腔诊所洗牙，提前一小时发消息提醒你", True),
            ("user", "user_speech", "等下，短信写的是静安寺分院，十点整，我刚看串行了。", False),
            ("assistant", "speech", "改过来了，周六上午十点整静安寺分院洗牙，九点提醒你出门。", False),
        ]),
        ("N163", "纠错改房贷还款日提醒", "correction", [
            ("user", "user_speech", "设个每月提醒，十五号中午十二点查一下房贷卡余额够不够。", False),
            ("assistant", "speech", "设好了，每月十五号中午十二点提醒你核对房贷还款卡里的余额，免得扣款失败", True),
            ("user", "user_speech", "不对，银行是十五号凌晨扣款，得提前到十三号晚上八点提醒我。", False),
            ("assistant", "speech", "改成每月十三号晚上八点提醒你查房贷卡余额，留足两天转账缓冲时间。", False),
        ]),
        ("N164", "纠错改炖排骨高压锅定时", "correction", [
            ("user", "user_speech", "帮我计个时，玉米排骨汤上汽后小火压二十五分钟。", False),
            ("assistant", "speech", "开始倒计时二十五分钟，时间一到就提醒你关火等高压锅自然泄压", True),
            ("user", "user_speech", "哎我放的是老藕不是玉米，得压三十五分钟才粉糯。", False),
            ("assistant", "speech", "改成三十五分钟倒计时，时间到了叫你关火焖一会儿再开盖。", False),
        ]),
        ("N165", "纠错改给客户发报价币种", "correction", [
            ("user", "user_speech", "帮我算一下，三百二十套配件每套四十五美元，总价是多少？", False),
            ("assistant", "speech", "三百二十乘四十五等于一万四千四百美元，按当前汇率折合人民币大约十万", True),
            ("user", "user_speech", "打住，刚核对邮件是四十五欧元，数量也是三百八十套。", False),
            ("assistant", "speech", "重新算好了，三百八十套乘四十五欧元总计一万七千一百欧元，按现价约合十三万四千元人民币。", False),
        ]),
        ("N166", "纠错改健身课私教日期", "correction", [
            ("user", "user_speech", "日历加一条，明天晚上七点半去健身房上核心力量私教课。", False),
            ("assistant", "speech", "加好了，明天晚上七点半核心力量私教课，提前半小时提醒你带运动鞋和水壶", True),
            ("user", "user_speech", "刚收到教练微信调到后天晚上八点了，改成练背。", False),
            ("assistant", "speech", "更新到后天晚上八点背部力量私教课，七点半准时提醒你出发。", False),
        ]),
        ("N167", "纠错改网购瓷砖面积估算", "correction", [
            ("user", "user_speech", "我家阳台长四米宽一米五，买六百乘六百的地砖要几块？", False),
            ("assistant", "speech", "阳台面积六平米，每块砖零点三六平米，算上百分之十损耗大概买十九块", True),
            ("user", "user_speech", "看错卷尺了，宽是一米八，而且要通铺八百乘八百的大砖。", False),
            ("assistant", "speech", "四米乘一米八是七点二平米，八百大砖每块零点六四平米，加上损耗买十三块比较稳妥。", False),
        ]),
        ("N168", "纠错改接机航班落地航站楼", "correction", [
            ("user", "user_speech", "今晚九点半去浦东T1接我爸，帮我盯一下堵不堵车。", False),
            ("assistant", "speech", "现在看晚高峰后去浦东T1高速畅通，大约五十分钟车程，你八点半出发正合适", True),
            ("user", "user_speech", "等下他发来登机牌是南航的，落在T2不是T1。", False),
            ("assistant", "speech", "那走T2到达层停车场，八点半出发刚好，停在P2库走连廊接人最省脚程。", False),
        ]),
        ("N169", "纠错改宠物狗粮每日喂食克数", "correction", [
            ("user", "user_speech", "柯基十公斤重，每天喂两百克狗粮，分两顿是不是每顿一百克？", False),
            ("assistant", "speech", "对，十公斤成年柯基每天两百克分早晚各一百克，平时零食热量记得扣出来", True),
            ("user", "user_speech", "刚抱上体重秤称了已经十二公斤了，医生让减到每日一百八十克。", False),
            ("assistant", "speech", "那就严格早晚各称九十克，用慢食碗拉长进食时间，零食暂时全停掉，一个月后再复称。", False),
        ]),
        ("N170", "纠错改孩子校车接送站名", "correction", [
            ("user", "user_speech", "记一下明早七点二十在桂花苑南门等孩子校车。", False),
            ("assistant", "speech", "记好了，明早七点二十桂花苑南门接送点，七点零五提醒你叫孩子出门", True),
            ("user", "user_speech", "班主任刚在群里改通知了，南门修路挪到东门超市门口，提前五分钟。", False),
            ("assistant", "speech", "更新成明早七点十五在桂花苑东门超市门口等校车，七点整提醒你准备出门。", False),
        ]),
        # --- Hurry / Skip (10: N171–N180) ---
        ("N171", "催促跳过洗衣机筒自洁原理", "hurry_skip", [
            ("user", "user_speech", "滚筒洗衣机胶圈发黑有霉味，怎么洗最彻底？", False),
            ("assistant", "speech", "滚筒洗衣机门封胶圈长期积水加上洗衣液残留，在温暖潮湿的环境下特别容易滋生黑曲霉菌，平时洗完衣服建议把门", True),
            ("user", "user_speech", "别讲原因了，我就拿着抹布站洗衣机前面呢，直接说涂啥。", False),
            ("assistant", "speech", "把除霉啫喱厚涂在发黑胶圈上静置四小时擦净，再放一块槽清洁剂开九十度筒自洁跑一遍就行。", False),
        ]),
        ("N172", "催促跳过汽车电瓶搭电科普", "hurry_skip", [
            ("user", "user_speech", "车放地库半个月打不着火，借了搭电线正负极怎么夹？", False),
            ("assistant", "speech", "汽车蓄电池长期停放会因为防盗系统和行车记录仪静默耗电导致亏电，搭电救援前一定要确认两辆车都是十二伏系统", True),
            ("user", "user_speech", "都是家用小车，你就按顺序告诉我四根夹子先夹哪根。", False),
            ("assistant", "speech", "红夹先夹亏电车正极再夹救援车正极，黑夹先夹救援车负极，最后夹亏电车发动机裸露金属搭铁，发动后倒序拆。", False),
        ]),
        ("N173", "催促跳过公积金贷款计算公式", "hurry_skip", [
            ("user", "user_speech", "首套公积金贷款八十万贷三十年，等额本息每月还多少？", False),
            ("assistant", "speech", "等额本息的还款方式是每个月偿还固定金额，前期利息占比高、本金占比低，具体公式需要根据最新五年期以上LPR", True),
            ("user", "user_speech", "直接按现在二点八五利率报个月供大概数就行。", False),
            ("assistant", "speech", "按二点八五利率算，八十万贷三十年等额本息每月大概还三千三百零八块，总利息约三十九万。", False),
        ]),
        ("N174", "催促跳过路由器桥接原理", "hurry_skip", [
            ("user", "user_speech", "家里两台路由器想组有线Mesh，网线插哪个口？", False),
            ("assistant", "speech", "有线Mesh回程相比无线中继能大幅降低跨墙衰减和延迟抖动，一般建议光猫改桥接由主路由拨号，再通过千兆交换", True),
            ("user", "user_speech", "我网线都穿好墙了，直接告诉我主路由和子路由各插哪个口。", False),
            ("assistant", "speech", "主路由任意LAN口接墙插，子路由那头直接插WAN口，两台同品牌通电按配对键两分钟就自动组好。", False),
        ]),
        ("N175", "催促跳过鱼刺卡喉解剖科普", "hurry_skip", [
            ("user", "user_speech", "刚吃鲈鱼感觉喉咙扎了根小刺，咽饭团管用吗？", False),
            ("assistant", "speech", "咽喉部位靠近扁桃体隐窝和食管入口，主动脉紧贴食管壁，民间传的吞馒头喝醋不但软化不了鱼骨，反而可能把刺推向", True),
            ("user", "user_speech", "行知道不能吞饭了，我现在该干啥？", False),
            ("assistant", "speech", "先轻轻咳嗽看能不能带出来，用手电照嗓子看得到就让家人拿镊子夹，看不到或者一咽口水就刺痛直接去医院耳鼻喉科取。", False),
        ]),
        ("N176", "催促跳过咖啡萃取率理论", "hurry_skip", [
            ("user", "user_speech", "意式咖啡机萃浓缩，十八克粉应该出多少克液？", False),
            ("assistant", "speech", "意式浓缩的风味平衡取决于粉液比、萃取时间和水温三个核心变量，通常中深烘豆子的理想萃取率在百分之十八到二十二", True),
            ("user", "user_speech", "别背书了，我就端着秤呢，直接说克数和秒数。", False),
            ("assistant", "speech", "十八克粉萃出三十六克咖啡液，总时间控制在二十五到三十秒之间，太快调细研磨，太慢调粗半格。", False),
        ]),
        ("N177", "催促跳过Git合并原理长篇", "hurry_skip", [
            ("user", "user_speech", "刚才把开发分支代码错提交到主分支了，还没推送怎么撤回？", False),
            ("assistant", "speech", "Git的提交本质上是移动分支指针指向新的树对象，只要还没有执行push推送到远程仓库，本地历史完全可以通过重置指针", True),
            ("user", "user_speech", "直接念命令，我想保留修改的文件只撤掉这次提交。", False),
            ("assistant", "speech", "运行 git reset --soft HEAD~1，提交记录会撤回，改过的代码全都稳稳留在暂存区里。", False),
        ]),
        ("N178", "催促跳过燃气热水器升数科普", "hurry_skip", [
            ("user", "user_speech", "两卫户型装燃气热水器，买十三升还是十六升？", False),
            ("assistant", "speech", "燃气热水器的升数指的是在进水温升二十五度的标准工况下每分钟能产出的热水量，北方冬天自来水基础温度只有几度", True),
            ("user", "user_speech", "直接给个结论，我家两个卫生间偶尔同时洗澡。", False),
            ("assistant", "speech", "直接买十六升带水量伺服器的型号，两个花洒同时开水温也不会忽冷忽热，十三升肯定不够用。", False),
        ]),
        ("N179", "催促跳过退税专项扣除政策", "hurry_skip", [
            ("user", "user_speech", "个税年度汇算里房贷利息和租房扣除能同时填吗？", False),
            ("assistant", "speech", "个人所得税专项附加扣除共有七大项，国家出台这套制度主要是为了减轻居民在住房、教育和赡养老人方面的综合税负", True),
            ("user", "user_speech", "我就填着表呢，直接说能不能同时选，选哪个划算。", False),
            ("assistant", "speech", "不能同时填，同一年度只能二选一；大城市租房每月扣一千五，首套房贷每月扣一千，哪边额度高直接选哪边。", False),
        ]),
        ("N180", "催促跳过相机焦段光学知识", "hurry_skip", [
            ("user", "user_speech", "微单出门旅游只带一颗定焦镜头，选三十五还是五十毫米？", False),
            ("assistant", "speech", "不同焦段决定了透视压缩感和视角宽窄，三十五毫米属于人文小广角能交代更多环境背景，五十毫米接近人眼单眼视角", True),
            ("user", "user_speech", "我主要拍街头建筑顺便拍拍同伴，直接帮我定一颗。", False),
            ("assistant", "speech", "选三十五毫米，既装得下街道建筑和餐桌美食，稍微凑近拍半身人像也不变形，一镜走天下最顺手。", False),
        ]),
        # --- Topic Switch (10: N181–N190) ---
        ("N181", "中途换题从红烧肉转问去油渍", "topic_switch", [
            ("user", "user_speech", "红烧肉炒糖色用冰糖还是白糖色泽更亮？", False),
            ("assistant", "speech", "用老冰糖炒出来的糖色最透亮红润，冷锅少油小火慢炒到冰糖融化冒密集枣红色小泡，立刻下焯好水的五花肉", True),
            ("user", "user_speech", "糟了刚溅我白T恤上一大块酱油点，现在拿啥洗不留印？", False),
            ("assistant", "speech", "趁湿立刻在污渍下面垫张纸巾，滴点洗洁精和几滴双氧水轻搓两分钟，千万别用热水直接烫，冷水冲净就看不出来了。", False),
        ]),
        ("N182", "中途换题从日本自由行转问交通卡", "topic_switch", [
            ("user", "user_speech", "秋天去京都赏枫，清水寺和岚山哪边早上人少？", False),
            ("assistant", "speech", "清水寺六点就开门，七点前赶过去拍二年坂三年坂几乎没人，光线也柔和；岚山小火车建议提前一个月抢五号露天车厢", True),
            ("user", "user_speech", "对了先问个实际点的，iPhone钱包里直接开西瓜卡怎么充值最方便？", False),
            ("assistant", "speech", "在苹果钱包点右上角加号选交通卡添加Suica，直接用绑定的外币信用卡或者银联借记卡充值，进站息屏一碰就过。", False),
        ]),
        ("N183", "中途换题从养猫挑猫粮转问猫草", "topic_switch", [
            ("user", "user_speech", "选猫粮看配料表，前三位应该重点看什么？", False),
            ("assistant", "speech", "前三位最好是明确的鲜肉或肉粉，比如鲜鸡肉、去骨三文鱼，粗蛋白保持在百分之三十六以上，避开玉米小麦这类高谷物", True),
            ("user", "user_speech", "对了它最近老干呕吐毛球，化毛膏和自己种猫草哪个好？", False),
            ("assistant", "speech", "自己水培大麦苗猫草最天然，每周让它啃几根就行；如果不爱吃草，用蛋黄冻干配无矿物油的膳食纤维化毛片也比传统化毛膏健康。", False),
        ]),
        ("N184", "中途换题从PPT配色转问字体嵌入", "topic_switch", [
            ("user", "user_speech", "做年终汇报PPT，深色背景配什么颜色重点字最清楚？", False),
            ("assistant", "speech", "深藏蓝背景正文用米白或浅灰，核心数据拿明黄或者青绿色高亮，每一页主辅色加起来别超过三种，投影仪上才不刺眼", True),
            ("user", "user_speech", "插一句，拷到会议室电脑老跑版，怎么把特殊字体一起打包进去？", False),
            ("assistant", "speech", "保存时进文件选项勾选将字体嵌入文件并选仅嵌入演示文稿中使用的字符，更稳妥的办法是再额外导出一份PDF备用。", False),
        ]),
        ("N185", "中途换题从阳台封窗转问晾衣架", "topic_switch", [
            ("user", "user_speech", "高层阳台封断桥铝窗户，玻璃选双层还是三层中空？", False),
            ("assistant", "speech", "如果不靠高架桥或主干道，双层中空加Low-E镀膜就够隔热；要是临街特别吵，升级双层夹胶中空玻璃降噪比三层更明显", True),
            ("user", "user_speech", "等一下，电动晾衣架电源线应该留在吊顶正中间还是靠墙？", False),
            ("assistant", "speech", "直接留在阳台顶面正中位置，甩出三十厘米零火地三根线接单控开关就行，记得避开梁体和窗帘盒安装槽。", False),
        ]),
        ("N186", "中途换题从跑步装备转问拉伸", "topic_switch", [
            ("user", "user_speech", "体重八十公斤刚开始慢跑，买哪种缓震跑鞋保护膝盖？", False),
            ("assistant", "speech", "大体重初跑者选厚底顶级缓震系，中底密度适中带足弓稳定支撑的款式，别一上来穿碳板竞速鞋反而容易伤脚踝", True),
            ("user", "user_speech", "先不说买鞋了，跑完五公里小腿外侧发紧，重点拉伸哪两个动作？", False),
            ("assistant", "speech", "先推墙弓步压后脚跟拉腓肠肌，再微微屈膝压后腿拉比目鱼肌，每侧静态保持三十秒，回家拿泡沫轴慢滚两分钟。", False),
        ]),
        ("N187", "中途换题从装修水电转问美缝", "topic_switch", [
            ("user", "user_speech", "厨房台面上面插座留几个比较够用？", False),
            ("assistant", "speech", "操作台至少留五个带独立开关的五孔插座，电饭煲、烧水壶、空气炸锅各占一个，再留两个机动的，省得天天拔插头", True),
            ("user", "user_speech", "顺便问一句，浅灰色柔光砖配环氧彩砂好还是普通亮光美缝剂？", False),
            ("assistant", "speech", "柔光砖一定配同色系哑光环氧彩砂，收口几乎隐形显得地砖连成一整片；亮光美缝会有明显反光条，破坏柔光质感。", False),
        ]),
        ("N188", "中途换题从买车保险转问年检", "topic_switch", [
            ("user", "user_speech", "车险续保三者险买两百万还是三百万划算？", False),
            ("assistant", "speech", "两百万升到三百万保费一般只贵一百多块钱，市区豪车多，建议直接上三百万外加医保外用药责任险更踏实", True),
            ("user", "user_speech", "哦对了，我车刚好满六年了，第一次上线年检要带啥证件？", False),
            ("assistant", "speech", "带行驶证原件、交强险电子保单和三角警示牌，提前在交管一二一二三处理完违章并预约检测站，半小时就能审完。", False),
        ]),
        ("N189", "中途换题从煮饺子转问蘸料", "topic_switch", [
            ("user", "user_speech", "速冻水饺冷水下锅还是开水下锅不容易破皮？", False),
            ("assistant", "speech", "冻饺子不用等水大开，锅底刚冒密集鱼眼泡大概七八十度时下锅，加一小撮盐轻轻顺着锅边推动，盖盖煮开点两次凉水", True),
            ("user", "user_speech", "对了冰箱里没蒜泥了，用家里常备调料怎么调个香点的蘸汁？", False),
            ("assistant", "speech", "两勺陈醋配一勺生抽、半勺香油，撒点葱花和一勺老干妈或者油泼辣子，滴两滴凉白开化开咸味，蘸啥饺子都香。", False),
        ]),
        ("N190", "中途换题从英语听力转问词典", "topic_switch", [
            ("user", "user_speech", "练职场英语口语，每天精听播客二十分钟有用吗？", False),
            ("assistant", "speech", "精听加跟读影子练习进步最快，挑一段三分钟的商务播客，先盲听大意，再逐句模仿连读重音，比泛听一小时管用得多", True),
            ("user", "user_speech", "等下顺便问个工具，电脑上看英文PDF论文哪款划词翻译最顺手？", False),
            ("assistant", "speech", "沉浸式翻译插件配Chrome或者Bob划词工具最好用，支持双语对照保留原排版，专业术语翻得比传统词典自然很多。", False),
        ]),
        # --- Negation / Pushback (10: N191–N200) ---
        ("N191", "反问否定拒绝大餐团建建议", "negation", [
            ("user", "user_speech", "部门十二个人周五下午团建，想找个轻松不尬的活动。", False),
            ("assistant", "speech", "十二个人刚好可以订个农家乐包栋搞户外烧烤，晚上再安排狼人杀和KTV唱歌", True),
            ("user", "user_speech", "大家平时加班够累了，不想跑郊区也不想唱歌尬聊，来点市区两小时搞定的。", False),
            ("assistant", "speech", "那就约市区找家安静的手工皮具或陶艺坊做两小时手作，完事旁边吃顿铜锅涮肉，九点前各自轻松回家。", False),
        ]),
        ("N192", "反问否定拒绝买贵价空气净化器", "negation", [
            ("user", "user_speech", "春天柳絮飞得厉害，家里老打喷嚏，怎么缓解？", False),
            ("assistant", "speech", "建议客厅和卧室各配一台带医用级HEPA滤网的除过敏原空气净化器，二十四小时开自动档运行", True),
            ("user", "user_speech", "我就过敏这三周，不想花大几千买两台机器占地方，有没有低成本办法？", False),
            ("assistant", "speech", "先在纱窗上贴一层防花粉静电过滤网，进门立刻换外衣用生理海盐水洗鼻子，每天湿拖一次地，几十块钱效果立竿见影。", False),
        ]),
        ("N193", "反问否定拒绝重油中餐便当", "negation", [
            ("user", "user_speech", "明天上班带午饭，有什么微波炉热完不腥不变味的菜？", False),
            ("assistant", "speech", "可以做一份青椒回锅肉或者咖喱土豆鸡块，再炒个蒜蓉油麦菜装进分格便当盒", True),
            ("user", "user_speech", "绿叶菜二次加热又黄又发苦，回锅肉也太油了，换个清爽点的。", False),
            ("assistant", "speech", "那就做番茄炖牛腩或者黑椒口蘑鸡腿肉，配菜换成焯水西兰花、胡萝卜和杏鲍菇，复热完颜色口感跟现炒的差不多。", False),
        ]),
        ("N194", "反问否定拒绝买专业微单相机", "negation", [
            ("user", "user_speech", "想记录家里刚出生的小宝宝成长，买啥设备拍照片好？", False),
            ("assistant", "speech", "一步到位可以买一台全画幅微单配五十毫米一点八定焦镜头，室内暗光虚化奶油感特别漂亮", True),
            ("user", "user_speech", "抱娃腾不出手也懒得导raw修图，肯定买完就吃灰，有没有顺手方案？", False),
            ("assistant", "speech", "直接用旗舰手机人像模式加实况照片拍，买个大内存容量和云相册自动同步，客厅装个柔和落地灯补光，出片率高十倍。", False),
        ]),
        ("N195", "反问否定拒绝喝浓咖啡提神", "negation", [
            ("user", "user_speech", "下午两点开会老犯困，怎么快速清醒过来？", False),
            ("assistant", "speech", "午饭后马上来一杯双份浓缩冰美式，再配两块黑巧克力，二十分钟咖啡因起效就能撑到下班", True),
            ("user", "user_speech", "我喝咖啡心慌晚上还失眠，别推荐含咖啡因的。", False),
            ("assistant", "speech", "午饭少吃一半精米白面防血糖骤升，两点前起身去洗手间用冷水冲十秒手腕，顺手啃半个苹果嚼脆东西提神效果特别好。", False),
        ]),
        ("N196", "反问否定拒绝去热门打卡景区", "negation", [
            ("user", "user_speech", "五一打算去南京玩两天，怎么安排行程舒服？", False),
            ("assistant", "speech", "第一天一早冲中山陵和明孝陵，下午逛夫子庙坐秦淮河画舫，第二天去南京博物院和玄武湖", True),
            ("user", "user_speech", "节假日夫子庙和博物院全是人挤人根本约不上，换点冷门能慢慢逛的地方。", False),
            ("assistant", "speech", "上午去紫金山下的灵谷寺和流徽榭散步，下午逛颐和路民国公馆区喝咖啡，傍晚去鱼嘴湿地公园看长江日落，清静又出片。", False),
        ]),
        ("N197", "反问否定拒绝报昂贵考研班", "negation", [
            ("user", "user_speech", "在职备考管理类联考，复习时间零碎怎么规划？", False),
            ("assistant", "speech", "建议报个周末全封闭面授集训班，配专职班主任每天打卡督学，花两三万块能省心不少", True),
            ("user", "user_speech", "周末要带娃根本出不去，预算也只够买书和网课，怎么自己安排？", False),
            ("assistant", "speech", "每天早起一小时刷数学和逻辑真题，午休三十分钟用软件背英语二高频词，周末晚上集中写一篇论证有效性分析，坚持四个月足够过线。", False),
        ]),
        ("N198", "反问否定拒绝安装复杂智能家居", "negation", [
            ("user", "user_speech", "想让家里老人在卧室起夜方便点，不用摸黑找开关。", False),
            ("assistant", "speech", "可以把全屋灯具换成智能吸顶灯，加装人体存在传感器和智能网关，在手机里编好夜间感应联动场景", True),
            ("user", "user_speech", "老人不会玩手机App，断网了更麻烦，有没有插上就用的傻瓜东西？", False),
            ("assistant", "speech", "直接买两个十几块钱的磁吸红外感应小夜灯，贴在床脚和卫生间门框下边，脚一落地暖光自动亮三十秒，充一次电用两个月。", False),
        ]),
        ("N199", "反问否定拒绝繁琐手工清洁地毯", "negation", [
            ("user", "user_speech", "客厅短毛地毯洒了半杯拿铁，怎么清理？", False),
            ("assistant", "speech", "可以用小苏打调成糊状刷上去，等自然风干再用吸尘器吸走，如果还有印子就整张卷起来送干洗店", True),
            ("user", "user_speech", "小苏打刷完发白更脏，三米大地毯我也搬不动送干洗。", False),
            ("assistant", "speech", "先拿干毛巾垂直按压把咖啡吸干千万别来回蹭，再用布艺清洗机配低泡洗剂一边喷温水一边抽吸两遍，几分钟就能吸干净。", False),
        ]),
        ("N200", "反问否定拒绝送花给朋友乔迁", "negation", [
            ("user", "user_speech", "好哥们新房搬家请吃饭，带两三百块的乔迁礼买啥好？", False),
            ("assistant", "speech", "可以订一束大花篮或者买一盆大型发财树盆栽送到门口，既喜庆又有面子", True),
            ("user", "user_speech", "他家猫啃绿植，花放两天就谢了挺浪费，来点实用耐放的。", False),
            ("assistant", "speech", "买一套高颜值骨瓷咖啡对杯或者一整套品牌厨房刀具礼盒，拆开当天就能摆上桌用，实用又不挑装修风格。", False),
        ]),
        # --- Consecutive Double Short Barge-in (10: N201–N210) ---
        ("N201", "连续两次打断改周末烧烤清单", "double_barge", [
            ("user", "user_speech", "帮我列个周末露营烧烤采购量，八个人，主要吃牛肉串和鸡翅。", False),
            ("assistant", "speech", "八个人大概备三斤牛肉串、两斤鸡翅，再配点烤肠", True),
            ("user", "user_speech", "有两个女生不吃红肉，牛肉减一半换成大虾。", False),
            ("assistant", "speech", "好，改成一斤半牛肉串、两斤基围虾、两斤鸡翅，再搭", True),
            ("user", "user_speech", "再加两斤口蘑和一箱无糖苏打水。", False),
            ("assistant", "speech", "记齐了：一斤半牛肉串、两斤大虾、两斤鸡翅、两斤口蘑，外加一箱无糖苏打水，八个人刚好。", False),
        ]),
        ("N202", "连续两次打断改通勤路线方式", "double_barge", [
            ("user", "user_speech", "明早八点从西二旗去国贸开会，开车还是坐地铁快？", False),
            ("assistant", "speech", "早高峰开车走京藏转二环至少一小时二十分，建议坐十三号线转十号线", True),
            ("user", "user_speech", "我得拎一台二十斤重的演示主机，地铁换乘太折腾。", False),
            ("assistant", "speech", "那打车走北五环转机场高速再下东三环，大概七点", True),
            ("user", "user_speech", "会议推迟到九点半了，九点半到就行。", False),
            ("assistant", "speech", "九点半到的话正好错开最堵的八点档，八点十分打车出发，五十分钟左右能稳稳送到国贸楼下。", False),
        ]),
        ("N203", "连续两次打断改家庭影院预算", "double_barge", [
            ("user", "user_speech", "客厅三米五视距想买台电视，预算五千买多大尺寸？", False),
            ("assistant", "speech", "三米五视距五千预算直接上七十五寸MiniLED电视，画质亮度", True),
            ("user", "user_speech", "电梯门比较窄，物业说八十五寸进不去，七十五寸我再加两千预算呢？", False),
            ("assistant", "speech", "七千预算选七十五寸高配款，分区背光能上千级，自带低音炮", True),
            ("user", "user_speech", "我们平时连回音壁，不要自带大音响，只要反光率低。", False),
            ("assistant", "speech", "那就锁定七十五寸带低反磨砂膜的高分区MiniLED机型，白天拉半帘也不泛白，直接接你现有回音壁。", False),
        ]),
        ("N204", "连续两次打断改给父母买手机", "double_barge", [
            ("user", "user_speech", "想给老爸换部手机，预算两千，主要看微信和刷新闻。", False),
            ("assistant", "speech", "两千块选大电池护眼直屏机型，六千毫安电池充一次电用两天，存储选", True),
            ("user", "user_speech", "他老爱拍孙子视频，内存得大，顺便加五百预算。", False),
            ("assistant", "speech", "两千五可以直接上五百一十二G版本，主摄带光学防抖拍娃不糊", True),
            ("user", "user_speech", "对了不要曲面屏，老人贴膜不好贴还容易摔碎边缘。", False),
            ("assistant", "speech", "妥了，两千五锁定纯直屏、五百一十二G大存储、大电池加光学防抖主摄，防摔又省心。", False),
        ]),
        ("N205", "连续两次打断改定时浇花提醒", "double_barge", [
            ("user", "user_speech", "帮我记个周期提醒，每三天给阳台的琴叶榕浇一次水。", False),
            ("assistant", "speech", "好的，设为每三天早上八点提醒你给琴叶榕浇水", True),
            ("user", "user_speech", "不对，琴叶榕怕涝，改成每周一次，周六上午。", False),
            ("assistant", "speech", "改好了，每周六上午九点提醒你检查盆土给琴叶榕浇水", True),
            ("user", "user_speech", "顺手把擦叶片和施薄肥也写进备注里，每月第一周弄。", False),
            ("assistant", "speech", "设好了：每周六上午九点提醒浇琴叶榕，每月第一个周六额外备注湿布擦叶加薄肥。", False),
        ]),
        ("N206", "连续两次打断改会议纪要发送", "double_barge", [
            ("user", "user_speech", "一会儿散会帮我把纪要发给研发组，重点标出上线时间。", False),
            ("assistant", "speech", "好，纪要整理完直接发研发组邮件列表，开头高亮上线节点", True),
            ("user", "user_speech", "产品和测试同学也要抄送，别漏了他们。", False),
            ("assistant", "speech", "收到，主送研发组，抄送产品组和测试组，把提测和上线", True),
            ("user", "user_speech", "再加上接口联调截止日期，标成红色加粗。", False),
            ("assistant", "speech", "明白，主送研发、抄送产品和测试，顶部加粗标红接口联调截止日和正式上线时间。", False),
        ]),
        ("N207", "连续两次打断改煮茶水温时间", "double_barge", [
            ("user", "user_speech", "帮我设个泡茶提醒，白毫银针九十度水温闷三分钟。", False),
            ("assistant", "speech", "开始三分钟倒计时，九十度泡银针头道正好出毫香", True),
            ("user", "user_speech", "我用的是盖碗投茶五克，三分钟会太浓，改四十秒。", False),
            ("assistant", "speech", "立刻改短到四十秒，盖碗快出水茶汤清甜不苦涩", True),
            ("user", "user_speech", "顺便记住第二泡加十秒，一会儿直接叫我。", False),
            ("assistant", "speech", "没问题，头泡四十秒倒计时走起来，出完汤你喊一声我接着给你计第二泡五十秒。", False),
        ]),
        ("N208", "连续两次打断改租车车型与天数", "double_barge", [
            ("user", "user_speech", "下周末去青岛玩三天，租辆紧凑型轿车大概多少钱？", False),
            ("assistant", "speech", "淡季紧凑型轿车含基础保险每天大概一百八，三天合计五百四左右", True),
            ("user", "user_speech", "临时多带两个大箱子，得换SUV才装得下。", False),
            ("assistant", "speech", "紧凑型SUV日均约两百六，三天加手续费大概八百五左右", True),
            ("user", "user_speech", "而且多待一天周一晚上才还车，算四天吧。", False),
            ("assistant", "speech", "四天紧凑型SUV含基础险和手续费总价大约一千一左右，建议加个车损免赔险开着更安心。", False),
        ]),
        ("N209", "连续两次打断改空调睡眠定时", "double_barge", [
            ("user", "user_speech", "帮我定个计划，卧室空调两小时后自动关机。", False),
            ("assistant", "speech", "好的，两小时后自动关闭卧室空调，防止半夜着凉", True),
            ("user", "user_speech", "全关了四点多会热醒，改三小时后调高两度吧。", False),
            ("assistant", "speech", "收到，改成三小时后升温两度继续低风运行", True),
            ("user", "user_speech", "再顺便把屏幕面板灯光也关掉，晃眼睛。", False),
            ("assistant", "speech", "安排妥当：立刻熄灭空调面板显示灯，三小时后自动升温两度并切静音低风。", False),
        ]),
        ("N210", "连续两次打断改读书打卡目标", "double_barge", [
            ("user", "user_speech", "帮我算算，一本四百二十页的书想两周读完每天看几页？", False),
            ("assistant", "speech", "四百二十除以十四，每天稳定看三十页就能准时读完", True),
            ("user", "user_speech", "周末两天我要陪家人基本没空看，只算十个工作日。", False),
            ("assistant", "speech", "那十个工作日每天看四十二页，早晚通勤各看二十一页", True),
            ("user", "user_speech", "其实前六十页我已经看完了，算剩下的就行。", False),
            ("assistant", "speech", "还剩三百六十页，分到十个工作日每天只要看三十六页，压力小多了。", False),
        ]),
    ]

    defs: List[Dict[str, Any]] = []
    for cid, title, subtype, steps in raw:
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "barge_in",
                "split": "train",
                "subtype": subtype,
                "steps": _mk_steps(steps),
            }
        )
    assert len(defs) == 50
    return defs


def _build_backchannel_defs() -> List[Dict[str, Any]]:
    """40 backchannel clips (N211–N250): 3 crisp user sentences + 2 varied breath-gap cues + concrete summary."""
    raw = [
        ("N211", "聊自己动手换纱窗经历",
         "家里客厅纱窗被猫抓破了好大一个洞，周末干脆自己买了卷金刚网和压条。",
         "嗯",
         "拆旧胶条挺快，就是装新网拉紧的时候手劲不够，来回返工了两遍。",
         "正常",
         "最后借着滚轮慢慢压进去总算绷平了，一共才花了三十块钱，比叫师傅上门省了两百。",
         "自己换纱窗最难的就是把四角拉均匀，返工两遍能压平手艺很不错了，下次买个带卡扣的滚轮会更省力。"),
        ("N212", "分享第一次烤酸种欧包",
         "最近迷上做天然酵母欧包，光养那个鲁邦种就连续喂了一周面粉。",
         "挺好",
         "昨晚折腾折叠发酵到十一点多，放冰箱冷藏了一整夜，今早拿铸铁锅预热烤的。",
         "真行",
         "刚出炉割口耳朵爆得特别漂亮，外皮脆脆的里面全是大气孔，配点黄油绝了。",
         "头一回养种就能烤出爆耳和大气孔太难得了，剩的欧包切片冷冻，早上喷点水复烤两分钟跟刚出炉一样脆。"),
        ("N213", "吐槽公司差旅报销系统改版",
         "我们公司这月换了新的报销系统，火车票发票必须一张张手动填车次和行程单号。",
         "够折腾",
         "我上周跑了三个城市攒了十几张票，光是核对住宿专票税率就改了三次被打回来。",
         "难怪",
         "折腾到刚才总算全部通过财务初审了，感觉比出差见客户还耗精力。",
         "新系统上线磨合期最磨人，下次出差每天晚上随手拍发票建草稿，回公司一键提交能少熬好多夜。"),
        ("N214", "聊陪老人去公园拍银杏",
         "前天趁天气放晴带外婆去植物园看银杏，老太太特意挑了件大红羊绒围巾。",
         "嗯",
         "本来担心走太多路她膝盖受不了，结果走两步歇一条长椅，精神头比我还足。",
         "挺好",
         "拍了七八十张照片，回家给她挑了九张精修发家族群，她高兴得翻来覆去看了半晚。",
         "老人出门最看重节奏舒服和被认真记录，挑几张光线最好的洗成六寸装相框放床头，她肯定天天看着开心。"),
        ("N215", "分享清理衣柜断舍离战果",
         "今天下狠心把主卧衣柜彻底翻了个底朝天，翻出一堆三年前买来吊牌都没摘的衣服。",
         "确实",
         "按两年没穿过就淘汰的标准，居然装满了三大个编织袋，感觉以前冲动消费太严重了。",
         "懂了",
         "品相好的挂二手平台回血了六百多，剩下的旧棉衣直接约上门回收捐掉了，衣柜瞬间空出一半。",
         "两年没穿就是最好的筛选红线，空出一半衣柜后按色系和季节挂齐，以后每天出门找衣服快一半，也更不容易重复买。"),
        ("N216", "吐槽早高峰地铁临时限流",
         "今早出门明明比平时早了十分钟，结果地铁站口因为信号检修开始分批限流。",
         "啊",
         "在寒风里排着蛇形队挪了二十分钟才刷上闸机，站台上又等了三趟车才挤进去。",
         "够呛",
         "还好进公司打卡刚好卡在九点零一分，差点把全勤奖给搭进去。",
         "遇到突发信号限流实在没办法，以后早高峰出门前刷一眼地铁官方实时客流，真堵死了直接换公交或骑车绕一站上车更稳。"),
        ("N217", "聊带孩子去科技馆体验",
         "周日带儿子去科技馆泡了整整一天，进门直奔航天展区对着返回舱模型看了半天。",
         "嗯",
         "下午还抢到了电磁表演的前排座位，头发被静电竖起来那会儿全场小朋友笑翻了。",
         "真行",
         "回程在车上他累得秒睡，但晚饭醒来还在追着我问火箭二级分离是怎么回事。",
         "这趟科技馆算是彻底把好奇心点着了，趁热给他找两集科普纪录片或者拼个简易火箭模型，印象会更深。"),
        ("N218", "分享自制低糖冰镇杨梅汤",
         "这周菜场本地杨梅刚上市，酸甜多汁，我就买了三斤回来自己熬杨梅汤。",
         "挺好",
         "先拿淡盐水泡了二十分钟把小虫泡干净，加点老冰糖和几片干山楂小火煮了半小时。",
         "对",
         "晾凉放冰箱冰透，下班回来倒一杯加两块冰，比外面奶茶店二十多一杯的还好喝。",
         "加山楂提酸解腻这招特别地道，一次煮的多可以分装冰格冻成杨梅冰球，兑气泡水喝能享用到下周。"),
        ("N219", "吐槽装宽带师傅爽约改期",
         "上周约好宽带师傅周三下午两点来拉光纤，我特意请了半天年假在家干等。",
         "啊",
         "结果等到三点半打电话过去，师傅才说前一家布暗管卡死了，得推迟到周四上午。",
         "难怪",
         "我跟客服投诉完，他们立马派了另一位片区师傅五点多过来，二十分钟就通网测速跑满千兆了。",
         "幸好及时找客服转派没白请半天假，千兆宽带拉通后记得用有线直连测下上传和延迟，趁工单没关有问题好立马调。"),
        ("N220", "聊学习用Notion管理阅读笔记",
         "以前看书划了一堆线，过两个月全忘光，上个月开始试着用数据库整理读书笔记。",
         "嗯",
         "每读完一章逼自己合上书用三句话复述核心观点，再打上主题标签方便以后检索。",
         "不错",
         "坚持记了四本书以后，前两天写项目方案居然直接翻出两条现成案例用上了。",
         "合上书自己复述这一步最值钱，真正把划线变成了可调用的知识，以后每季度挑半小时回看一次标签目录，复用率还会更高。"),
        ("N221", "分享周末骑行环湖四十公里",
         "这周六跟骑友约着环东湖骑了一圈，全程四十公里，迎着清晨的湖风特别痛快。",
         "真行",
         "骑到二十五公里那段长缓坡大腿有点发酸，靠着降档拉高踏频咬牙顶上去了。",
         "对",
         "终点一起喝了碗热腾腾的牛肉粉丝汤，虽然回来小腿微酸，但整个人精气神全回来了。",
         "爬坡降档保踏频是最护膝的骑法，今晚泡个热水脚再给股四头肌拉伸十分钟，明天上班腿基本就不酸了。"),
        ("N222", "吐槽网购生鲜水果缺斤短两",
         "前几天看直播间卖四川春见耙耙柑特别便宜，下单买了一箱号称带箱五斤的。",
         "嗯",
         "收到一拎就觉得轻飘飘的，上厨房秤一称连厚纸箱才四斤二两，里面还坏了两个。",
         "够呛",
         "我当场拍了称重视频找平台客服，倒挺干脆，直接按缺重和坏果比例退了一半钱。",
         "开箱随手过秤录视频这习惯太省事了，维权一步到位，以后买生鲜优先看净重标注和坏果包赔条款能少踩一半坑。"),
        ("N223", "聊给老房子卫生间换花洒",
         "租的房子原装花洒出水像滋水枪一样分叉，洗澡特别闹心，我就自己网购了套增压喷头。",
         "正常",
         "本来怕生锈拧不下来，垫着干毛巾拿活动扳手反向一使劲，居然挺顺滑就拆掉了。",
         "挺好",
         "缠上生料带把新软管和喷头装好，试水那一下水柱又密又柔，几十块钱幸福感拉满。",
         "这种不伤墙面的小改装最适合租房党，退租时原装花洒留着装回去，新花洒还能带去下一套房继续用。"),
        ("N224", "分享帮同事排查线上内存泄漏",
         "昨天下午测试环境服务跑着跑着老重启，开发同事查了两小时日志没找到头绪。",
         "啊",
         "我帮着拉了一份堆内存快照对比，一眼发现缓存字典只管往里塞临时会话却忘了设过期清理。",
         "精准",
         "补上TTL过期机制和最大容量上限重新压测，内存曲线稳稳压成一条直线，大家提前一小时下班。",
         "拿前后两份堆快照做差值定位内存泄漏最快最准，顺手把这条缓存上限写成代码评审检查项，以后同类型坑就不会再踩了。"),
        ("N225", "聊第一次独自开车走高速",
         "拿本两年一直在市区蹭车，昨天鼓起勇气自己上高速开了一百八十公里回老家。",
         "真行",
         "刚进匝道并线那会儿手心全是汗，稳住限速走中间车道半小时后心态慢慢就松弛下来了。",
         "对",
         "全程零急刹，进服务区休息了一次，比导航预计只慢了十分钟平安到家，感觉自己真出师了。",
         "走中间车道、留足跟车距离加上中途进服务区歇一次，新手上高速最稳的习惯你全做到了，多跑两趟就彻底游刃有余了。"),
        ("N226", "吐槽理发店办卡推销话术",
         "中午趁午休去楼下理发店修个刘海，刚坐下发型师就开始夸我发质干得做深层护理。",
         "懂了",
         "洗头的时候又换了两个店长轮番推荐充三千送一千的会员卡，耳朵听得直起茧。",
         "够呛",
         "我咬死说下个月就外派调岗才算消停，剪完头结完账头也不回就走了，下次再也不进这家了。",
         "用外派调岗当理由挡办卡太机智了，以后剪基础发型直接找只做单剪不推销的快剪店，十五分钟清清静静搞定。"),
        ("N227", "分享学会给机械表调日历避坑",
         "刚入手人生第一块入门机械表，说明书上特意标红晚上九点到凌晨三点别调日历。",
         "对",
         "一查才知道那几个小时日历齿轮正好咬合着，强行快调特别容易把内部小齿拨断。",
         "确实",
         "现在我每次停表重戴都先把指针拨到六点半安全区，调好日期星期再对准当前时间，踏实多了。",
         "先转到六点半再调日历是最稳妥的铁律，另外平时摘下来尽量远离音箱、手机和磁吸包扣，防受磁能省下一次消磁保养。"),
        ("N228", "聊小区业委会换物业风波",
         "我们小区旧物业收着高价物业费，电梯老坏楼道灯半年不修，业主群吵了好几个月。",
         "难怪",
         "业委会熬了好多晚把账目公示和投票流程走规范，上周末终于凑够双过半人数表决解聘了。",
         "真行",
         "新物业进场头一周就把地库积水和门禁全修利索了，大家现在进出小区心情舒畅多了。",
         "业委会肯把投票程序走扎实太关键了，新物业刚进场记得把合同里的设施维保考核条款盯紧，长久服务才不滑坡。"),
        ("N229", "分享学打羽毛球反手高远球",
         "练羽毛球半年正手勉强能打到底线，一到别人压我反手位就只能被动挑个半场球。",
         "正常",
         "这周请教练专门抠了两节课，才发现我以前老拿大臂硬抡，手腕内旋和顶肘根本没做出来。",
         "对",
         "今天多球练习按着背对球网闪动发力的要领，居然连续抽回去七八个过顶深球，爽透了。",
         "反手最怕硬抡胳膊，你把背身转体、架肘和拇指顶发力连顺了就已经过了最大门槛，接下来每周保持一百个定点击球就能稳住手感。"),
        ("N230", "吐槽智能门锁半夜没电报警",
         "昨晚凌晨一点多客厅突然滴滴滴响个不停，吓得我以为进贼了，爬起来一看是门锁低电量提示。",
         "够呛",
         "翻遍抽屉只找到四节五号电池，可门锁需要八节，大晚上又不想惊动邻居借。",
         "啊",
         "只好先拿充电宝插在应急口上顶了一宿，今早下楼第一件事就买了两板碱性电池全换上了。",
         "半夜被低电报警吵醒真够折腾的，以后记得备一盒全新碱性电池专供门锁，千万别买碳性电池容易漏液腐蚀主板。"),
        ("N231", "聊给爸妈教会用打车软件",
         "以前我爸妈去医院复查老在路边顶着太阳拦空车，有时站二十分钟都打不到。",
         "嗯",
         "这周末我在他们手机桌面把打车关怀模式放得大大的一键直达，还提前存好了医院和家两个常用地址。",
         "挺好",
         "带着他们实操叫了两趟短途车，今天早上我妈已经自己打车去买菜回来，特骄傲。",
         "把常用地址存好再带着实操两趟比口头教十遍都管用，顺手把你的号码设为紧急联系人和行程分享，老人出门你更放心。"),
        ("N232", "分享做播客第一期录音复盘",
         "跟朋友筹备了两个月的播客，昨晚终于在书房挂着厚窗帘把第一期四十分钟录完了。",
         "真行",
         "回听干音才发现我俩紧张得语速飞快，而且满嘴都是然后和那个之类的口癖。",
         "正常",
         "今天花两小时把气口和废话剪干净，加上片头音乐居然听着还挺像那么回事。",
         "第一期敢录完发出来就已经超过九成光想不做的人了，下期录之前在麦克风边贴张小纸条提醒慢半拍，后期剪辑能省一半工夫。"),
        ("N233", "吐槽周末去网红餐厅排长队",
         "听同事吹城南新开了家炭火烤肉有多绝，周末特意提前一小时五点就去拿号。",
         "嗯",
         "结果前面已经排了六十多桌，硬是在门口吹着风等了快两个小时才坐进位子。",
         "够呛",
         "端上桌味道其实也就中规中矩，肉片切得还薄，以后再也不跟风为网红店浪费两小时了。",
         "热门新店刚开业溢价和排队成本最高，真想尝鲜不如选工作日中午错峰，或者等热度退两个月再看真实回头客评价。"),
        ("N234", "聊整理老相册扫描数字化",
         "回老家翻出三大本发黄的九十年代胶卷相册，好几张边角都已经开始粘膜褪色了。",
         "确实",
         "趁放假我用扫描软件配着台灯一张张翻拍校色，按年份建文件夹存进了云盘和硬盘。",
         "挺好",
         "晚上投屏到客厅电视上全家人一起看，我爸指着自己年轻那会儿骑二八大杠的照片笑得合不拢嘴。",
         "赶在胶卷相纸彻底褪色前数字化太值了，顺手把重要照片里的人物时间和地点写进文件名里，隔几十年翻出来都有据可查。"),
        ("N235", "分享尝试番茄工作法改拖延",
         "之前写周报和文档老忍不住刷手机消息，两小时的活能磨蹭到下班前才赶完。",
         "懂了",
         "这周逼着自己把手机扣在抽屉里，严格设二十五分钟专注倒计时，响铃才允许起身喝水看消息。",
         "不错",
         "没想到今天上午连跑四个番茄钟就把整份季度复盘写完了，效率翻了一倍不止。",
         "把手机移出视线再切分成二十五分钟小块，启动阻力一下就小了，连续四个番茄钟后记得歇够十五分钟，下午才不掉电。"),
        ("N236", "吐槽空调外机共振嗡嗡响",
         "最近一开卧室空调制热，墙体就传来一阵阵低频嗡嗡声，半夜吵得根本睡不着。",
         "难怪",
         "探头出去看才发现外机支架有一颗膨胀螺丝松了，压缩机一起转铁架子跟着贴墙抖。",
         "啊",
         "叫师傅上门把支架重新紧固，四角垫上厚橡胶减震垫，现在开最大风屋里安静得几乎听不见外机声。",
         "低频共振最折磨人，幸亏查出是螺丝松动加缺减震垫，顺便每年入夏入冬前看一眼支架防锈情况，安全又静音。"),
        ("N237", "聊跟邻居合伙拼单团购农场菜",
         "我们这栋楼有位阿姨认识郊区生态农场，每周三组织大家拼单直采当天现摘的蔬菜。",
         "挺好",
         "虽然不能挑花样都是盲盒配菜，但西红柿切开全是沙瓤，菠菜清炒一下甜得不得了。",
         "真行",
         "算下来比精品超市便宜四成，还顺带认识了楼上楼下好几个爱做饭的邻居，平时经常互换菜谱。",
         "现摘当季菜本身鲜度就赢一大截，还能顺便把邻里关系处热乎，平时收到不常吃的菜正好在群里交换做法，一点不浪费。"),
        ("N238", "分享第一次去听交响音乐会",
         "以前总觉得听古典音乐会门槛太高怕睡着，昨晚朋友多出一张票硬拉我去剧场体验。",
         "嗯",
         "选的是久石让和德沃夏克专场，大提琴和铜管齐鸣那一刻整个厅的声场震得鸡皮疙瘩都起来了。",
         "确实",
         "现场那种纯粹的乐器共鸣跟耳机里完全两码事，散场路上我已经在看下个月的演出排期了。",
         "从熟悉旋律和浪漫派交响曲入坑体验最好，下次选池座中间靠前或者二楼正中第一排，声场平衡和视野比最前排还舒服。"),
        ("N239", "吐槽给电动车补胎遇到高价",
         "前天骑电瓶车上班半路后轮扎了颗自攻钉，推着走了一公里才找到个路边修车摊。",
         "够呛",
         "老板看我赶时间张口就要八十块换整条内胎，说真空胎补不住必须换新的。",
         "啊",
         "我留了个心眼推到前面两百米连锁店，人家拿蘑菇钉十来分钟补得严严实实，才收了二十五。",
         "真空胎扎在胎面正面用冷补胶片或蘑菇钉完全能补牢，以后遇到急着让你换整胎的摊子多问一句，能省下不少冤枉钱。"),
        ("N240", "聊练习极简手账记录开销",
         "月底老纳闷工资到底花哪儿去了，上月开始每天睡前花两分钟把每笔开销顺手记一笔。",
         "挺好",
         "月底拉出分类汇总吓了一跳，光是不经意买的冰美式、便利店零食和会员自动续费就花了一千多。",
         "确实",
         "把三个早不用的视频会员关掉，公司自己冲挂耳，这个月还没降生活质量就多攒下八百块。",
         "记账最大的价值就是把隐形小额漏水全照出来，把常用订阅集中设成日历提醒，以后每月复盘五分钟就能稳稳守住预算。"),
        ("N241", "分享在家烤蒜香黄油法棍成功",
         "超市打折买了根长法棍，啃了一半第二天硬得跟木头棍子似的差点直接扔了。",
         "正常",
         "刷到个教程把它斜切厚片，把软化黄油拌上蒜末、欧芹碎和一小撮海盐厚厚涂上去。",
         "不错",
         "空气炸锅一百八十度烤了六分钟，满屋子蒜香味，咬下去咔嚓脆，一盘子十分钟全抢光。",
         "把隔夜硬法棍变成蒜香脆片最不浪费，剩下的面包边切丁烤干还能当奶油蘑菇汤或者沙拉的脆面包丁。"),
        ("N242", "吐槽体检报告看到甲状腺结节",
         "上周拿体检报告看到写了甲状腺三级结节，当时心一下就悬起来，网上越查越慌。",
         "懂了",
         "今天一早挂了三甲医院专科号让医生看了原片，医生笑着说形态规则边界清，良性概率极高。",
         "挺好",
         "既不用吃药也不用开刀，只要半年到一年复查一次B超就行，走出诊室感觉肩膀瞬间轻了十斤。",
         "体检报告专业词看着吓人，找专科医生看原片才是最定心的办法，把复查时间设进明年日历，平时少熬夜放宽心就好。"),
        ("N243", "聊给旧笔记本加内存清灰重生",
         "家里那台用了五年的笔记本开十个网页风扇就跟起飞一样，本来都打算花六千换新机了。",
         "嗯",
         "周末照着拆机视频拧开后盖，散热片上糊了厚厚一层棉絮，顺手换了新硅脂加了根十六G内存条。",
         "真行",
         "合上盖子一开机安静得像新电脑，多开表格剪小视频丝滑得很，一共才花了两百多块。",
         "清灰换硅脂加内存堪称老电脑延寿三件套，省下好几千换机钱，顺便把系统盘垃圾清一清再战两三年完全没问题。"),
        ("N244", "分享帮朋友搬新家高效打包法",
         "这周六去帮大学室友搬家，本来以为得折腾一整天，结果他提前准备得特别有条理。",
         "嗯",
         "所有纸箱按房间贴了不同颜色的便利贴，易碎餐具全用卫衣毛巾包着，电线都装进了透明自封袋。",
         "真行",
         "搬家师傅三趟车两小时就运完归位，晚上六点我们居然已经在干净客厅吃上火锅了。",
         "按房间贴色标加用衣物缓冲易碎品太聪明了，既省泡泡纸拆箱也不用满屋乱翻，以后你自己搬家直接照这套模板抄就行。"),
        ("N245", "吐槽打网约车遇到车内烟味重",
         "早上打车去见重要客户，拉开车门一股陈年二手烟味扑面而来，呛得我直咳嗽。",
         "够呛",
         "外面下着大雨不好半路重叫，只好全程开着半扇窗吹风，下车时西装上还是沾了一点味儿。",
         "难怪",
         "下车随手喷了点随身淡香水又在后台匿名反馈了车内异味，以后见客户还是选优选车稳妥点。",
         "赶上雨天不好换车确实闹心，以后重要行程优先勾无烟车或舒适车型，公文包里常备小支织物除味喷雾应急很管用。"),
        ("N246", "聊阳台种圣女果终于结果子",
         "开春在阳台花盆里随便埋了几颗圣女果苗，每天下班浇水打杈伺候得跟宝贝似的。",
         "挺好",
         "前阵子开了满枝小黄花我还怕室内没蜜蜂授粉，拿棉签一朵朵轻轻点了一遍。",
         "真行",
         "昨天居然发现挂了十几串青绿的小果子，最底下那两颗已经开始泛红了，成就感爆棚。",
         "手工用棉签授粉都能挂十几串果太厉害了，挂果期多晒太阳稍微补点磷钾肥，等彻底红透摘下来甜度比买的高得多。"),
        ("N247", "分享戒掉晚饭后吃夜宵小技巧",
         "以前每天晚上十点追剧嘴巴就寂寞，动不动点烧烤奶茶，半年悄无声息胖了八斤。",
         "懂了",
         "最近试了个狠招，晚上八点吃完水果直接去把牙刷得干干净净，心理上就懒得再弄脏嘴了。",
         "不错",
         "真饿得慌就泡杯热洋甘菊茶顶一顶，坚持三周晚上睡觉胃舒服多了，体重也掉了四斤。",
         "早刷牙建立停食开关这一招成本零、执行力极高，既护牙又控体重，只要稳住晚饭蛋白质吃够就不容易半夜饿醒。"),
        ("N248", "吐槽参加线上英语口语角冷场",
         "昨晚报了个线上英语口语小组想练练胆子，结果六个人进语音房全开着静音谁也不先开口。",
         "啊",
         "主持人抛完话题冷场了整整一分钟，我实在受不了只好硬着头皮第一个磕磕巴巴聊了三分钟。",
         "真行",
         "没想到我一破冰大家话匣子全打开了，聊完一小时居然还有点意犹未尽。",
         "第一个主动开口最练胆量，其实群里大家水平都差不多只是怕说错，下次提前准备三个顺嘴的日常话题，一开麦就占主场。"),
        ("N249", "聊周末去郊区采摘草莓体验",
         "周天开车带家人去郊区大棚摘红颜草莓，刚掀开门帘那股甜香就扑脸上了。",
         "挺好",
         "老板教我们挑果蒂微微上翘、通体深红不畸形的，摘下来擦擦灰一口咬下去全是蜜汁。",
         "确实",
         "最后满满提了四大篮回来，算账虽然比菜场贵一截，但一家人边摘边笑这半天值回票价了。",
         "带壳现摘的新鲜草莓跟冷链运几天的风味没法比，没吃完的千万别沾水直接带蒂垫厨房纸冷藏，吃多少洗多少能放三天。"),
        ("N250", "分享修好家里的老式机械挂钟",
         "客厅墙上那口老挂钟跟了我们家十几年，前阵子走着走着老慢半小时，家里人都说扔了换新的。",
         "嗯",
         "我舍不得那块实木外壳，网上花十八块钱买了个静音扫秒机芯，照着轴长挑对型号自己换上。",
         "真行",
         "把旧指针轻轻压回轴心装上电池，现在分秒不差连滴答声都没了，老物件又活过来了。",
         "十八块钱换机芯既保住了十几年的老实木壳子又升级成静音款，安装指针时确保三根针平行不刮蹭就能稳稳再走好多年。"),
    ]

    defs: List[Dict[str, Any]] = []
    for cid, title, u1, bc1, u2, bc2, u3, summary in raw:
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "backchannel",
                "split": "train",
                "subtype": "three_seg_monologue",
                "steps": _mk_steps([
                    ("user", "user_speech", u1, False),
                    ("assistant", "backchannel", bc1, False),
                    ("user", "user_speech", u2, False),
                    ("assistant", "backchannel", bc2, False),
                    ("user", "user_speech", u3, False),
                    ("assistant", "speech", summary, False),
                ]),
            }
        )
    assert len(defs) == 40
    return defs


def _build_side_talk_defs() -> List[Dict[str, Any]]:
    """35 side_talk clips (N251–N285): 17 pure side-talk + 18 side-talk with assistant turn."""
    # --- Part A: 17 pure side-talk (assistant 100% silent) ---
    pure = [
        ("N251", "纯旁白电梯里跟邻居打招呼",
         "早啊张叔，买这么多菜回来，帮您按一下十二楼吧，慢点拿别掉了。"),
        ("N252", "纯旁白咖啡店核对取餐号",
         "你好，三零六号冰拿铁是我的吗？麻烦再多给一根吸管和两张餐巾纸，谢谢啊。"),
        ("N253", "纯旁白停车库跟保安问出口",
         "师傅您好，请问从这儿往西门出去是左转直走吗？刚才扫码已经缴完费了。"),
        ("N254", "纯旁白跟同事确认午饭拼单",
         "小陈你中午点哪家黄焖鸡？顺手帮我加一份微辣中份多要土豆，钱一会儿微信转你。"),
        ("N255", "纯旁白菜场跟摊主挑排骨",
         "老板给我剁两斤前排，要肥瘦相间那块，剁小块点回家炖汤用，顺便送根葱呗。"),
        ("N256", "纯旁白家里喊家人拿晾衣撑",
         "阳台外面快下雨了，你顺手把晾在栏杆上的床单先收进来，别淋湿了晚上没法铺。"),
        ("N257", "纯旁白快递驿站报取件码",
         "你好取两个件，尾号四九幺零，一个在二号货架三层，另一个是大箱子麻烦帮看下。"),
        ("N258", "纯旁白健身房问人器械轮流用",
         "哥们你这台高位下拉还有几组？要不咱俩插空轮流做，我把插销重量调完再给你还原。"),
        ("N259", "纯旁白医院挂号窗口核对医保卡",
         "你好挂今天上午皮肤科普通号，这是我的社保卡和病历本，请问诊室在三楼东侧吗？"),
        ("N260", "纯旁白宠物店接狗核对洗护项目",
         "你好来接豆豆，刚才说顺便把脚底毛剃干净、指甲剪短点，都弄好了是吧？谢谢哈。"),
        ("N261", "纯旁白洗车店嘱咐清理脚垫",
         "师傅里外精洗就行，后排脚垫沾了点泥帮忙重点冲一下，后备箱纸箱不用动。"),
        ("N262", "纯旁白茶水间跟同事借充电线",
         "周哥你工位上有苹果老接口的充电线吗？借我救急充十分钟，完事立马给你送回去。"),
        ("N263", "纯旁白面包店挑选吐司切片",
         "你好这个全麦核桃吐司帮我切成厚片吧，再拿两个碱水结，不用袋子我自带帆布包了。"),
        ("N264", "纯旁白球馆前台续订一小时场地",
         "美女，四号羽毛球场我们再续订一个小时到九点行吗？顺便拿两瓶常温矿泉水一起扫。"),
        ("N265", "纯旁白高铁车厢礼貌换座沟通",
         "不好意思打扰一下，我跟我母亲票隔了一排，方便跟您换个靠过道的位置吗？谢谢您啊。"),
        ("N266", "纯旁白家里提醒孩子写完作业收拾书包",
         "写完数学卷子赶紧把文具盒和美术颜料装进书包里，别明早出门又到处找红领巾。"),
        ("N267", "纯旁白接物业电话确认上门抄水表",
         "喂你好，我在家呢，水表井钥匙就在门卫那儿，你直接上来就行，按门铃我给你开门。"),
    ]

    # --- Part B: 18 side-talk + return to assistant (assistant silent during side-talk!) ---
    with_asst = [
        # (id, title, mode, steps)
        ("N268", "插话收外卖后问汤品加热时间", "side_then_ask", [
            ("user", "side_talk", "你好放门口小桌子上就行，辛苦了慢走啊。", False),
            ("pause", 620),
            ("user", "user_speech", "对了，塑料打包盒装的紫菜蛋花汤能直接放微波炉叮吗？", False),
            ("assistant", "speech", "先看盒底有没有PP5和微波炉标志，没有或者盒盖发软的话最好倒进陶瓷碗里，中高火加热一分半钟最安全。", False),
        ]),
        ("N269", "插话招呼同事打印后问双面排版", "side_then_ask", [
            ("user", "side_talk", "小刘打印机没纸了，麻烦帮我从底下柜子抽一包A4纸塞进去，谢啦。", False),
            ("pause", 650),
            ("user", "user_speech", "顺便问下，横向PPT双面打印想翻页不倒过来，选长边翻转还是短边翻转？", False),
            ("assistant", "speech", "横向页面像翻书那样左右翻选短边翻转，像翻台历那样上下翻才选长边翻转，通常横向PPT选短边翻转最顺手。", False),
        ]),
        ("N270", "插话叮嘱家人锁门后问防盗锁芯", "side_then_ask", [
            ("user", "side_talk", "你出门记得顺手把厨房窗户关严实，防盗门听见落锁声再走啊。", False),
            ("pause", 600),
            ("user", "user_speech", "对了，换机械防盗门锁芯，现在买B级还是C级靠谱？", False),
            ("assistant", "speech", "直接买国标C级纯铜叶片锁芯，防技术开启时间超过两百七十分钟，换之前先量好门厚和左右偏心距再下单。", False),
        ]),
        ("N271", "插话跟理发师说完再问护发素用法", "side_then_ask", [
            ("user", "side_talk", "鬓角推薄一点就行，头顶留长别打太碎，谢谢师傅。", False),
            ("pause", 640),
            ("user", "user_speech", "问一下，发尾干枯涂护发素是不是得避开头皮？", False),
            ("assistant", "speech", "对，护发素只涂在耳朵以下的中段和发尾，停留两三分钟冲净就行，抹到头皮容易堵塞毛囊让头发更爱出油。", False),
        ]),
        ("N272", "插话帮邻座拿行李后问机舱限重", "side_then_ask", [
            ("user", "side_talk", "来我帮您托一把，箱子横着放进去盖子才扣得上，不客气。", False),
            ("pause", 600),
            ("user", "user_speech", "问个问题，国内廉价航空随身登机箱一般限重几公斤？", False),
            ("assistant", "speech", "国内低成本航司手提行李通常限重七公斤，而且对箱子尺寸卡得紧，超重现场补托运很贵，最好起飞前一天在App提前买额度。", False),
        ]),
        ("N273", "插话跟家人分水果后问芒果保存", "side_then_ask", [
            ("user", "side_talk", "这盘切好的先拿去客厅吃，剩下的放厨房台面别塞冰箱啊。", False),
            ("pause", 620),
            ("user", "user_speech", "对了，还没完全熟透的凯特芒果怎么放不容易烂？", False),
            ("assistant", "speech", "没熟的芒果千万别冷藏否则会冻黑不熟，用报纸包好放阴凉通风处催熟，闻到浓果香、蒂部变软再冷藏两小时口感最好。", False),
        ]),
        ("N274", "插话回快递员短信电话后问保价", "side_then_ask", [
            ("user", "side_talk", "喂师傅，我把电脑放物业前台了，气泡膜都包好了，取走后单号发我一声。", False),
            ("pause", 650),
            ("user", "user_speech", "顺便问下，寄五千块的二手笔记本保价费大概收多少？", False),
            ("assistant", "speech", "顺丰或京东保价费率一般是千分之五左右，保五千大概花二十五块，发货前一定当着快递员面拍开机视频和封箱照片留底。", False),
        ]),
        ("N275", "插话嘱咐队友热身后问抽筋处理", "side_then_ask", [
            ("user", "side_talk", "老吴别急着上场扣杀，先绕场慢跑两圈把脚踝和肩袖拉开了再打。", False),
            ("pause", 600),
            ("user", "user_speech", "问一下，打球突然小腿抽筋怎么最快拉松？", False),
            ("assistant", "speech", "立刻坐下伸直膝盖，用力把脚尖往自己身体方向勾住保持二十秒，同时轻揉发硬的小腿肚，缓过来后及时补点淡盐水或电解质。", False),
        ]),
        ("N276", "插话跟药房核对清单后问维生素时间", "side_then_ask", [
            ("user", "side_talk", "你好就拿这两盒维生素D3和一瓶人工泪液，刷医保个账就行。", False),
            ("pause", 620),
            ("user", "user_speech", "对了，维生素D3空腹吃还是跟着饭吃吸收好？", False),
            ("assistant", "speech", "维生素D3是脂溶性的，跟着含一点油脂的正餐比如早饭或午饭一起吃吸收率最高，尽量别放在临睡前吃免得影响褪黑素分泌。", False),
        ]),
        ("N277", "插话跟副驾看路牌后问胎压报警", "side_then_ask", [
            ("user", "side_talk", "帮我看一眼前面那个出口是不是往绕城南线，别错过了还得绕十公里。", False),
            ("pause", 600),
            ("user", "user_speech", "仪表盘胎压灯亮了但车开着没跑偏，还能开去修理厂吗？", False),
            ("assistant", "speech", "先靠安全区下车绕车看四条胎有没有明显瘪下去，如果没完全漏光且胎压在一点八以上，打开双闪低速开到最近补胎店就行。", False),
        ]),
        ("N278", "先问腌肉嫩滑再对家人喊买葱", "ask_then_side", [
            ("user", "user_speech", "炒牛肉丝怎么腌才又嫩又不老？", False),
            ("assistant", "speech", "逆着纹理切薄丝，加一勺生抽、两勺清水顺着一个方向抓到肉把水吃进去，再拌一点玉米淀粉和食用油封住水分，大火滑炒二十秒出锅。", False),
            ("pause", 650),
            ("user", "side_talk", "哎你下楼倒垃圾顺手去小卖部买两块钱小葱和一块生姜，家里刚好用光了。", False),
        ]),
        ("N279", "先问高铁充电口再对邻座让位", "ask_then_side", [
            ("user", "user_speech", "复兴号二等座的充电插座在什么位置？", False),
            ("assistant", "speech", "复兴号二等座的电源插座和USB口一般藏在两个座椅扶手正中间的下方缝隙里，或者前排座椅靠背最底下。", False),
            ("pause", 640),
            ("user", "side_talk", "哦您要进去是吧，稍等我把腿收一下包拿起来，您慢点过。", False),
        ]),
        ("N280", "先问打印机双面再接前台电话", "ask_then_side", [
            ("user", "user_speech", "Word文档里怎么只把第三页改成横向，其他页保持竖向？", False),
            ("assistant", "speech", "在第三页开头和结尾分别插入下一页分节符，光标停在第三页里点页面布局把纸张方向改成横向，前后页就不会跟着变。", False),
            ("pause", 650),
            ("user", "side_talk", "喂前台你好，嗯访客张经理到了是吧，麻烦请他先在三号洽谈室坐两分钟，我马上过去。", False),
        ]),
        ("N281", "先问羽绒枕清洗再喊孩子关电视", "ask_then_side", [
            ("user", "user_speech", "乳胶枕脏了能扔洗衣机里洗或者暴晒吗？", False),
            ("assistant", "speech", "乳胶枕既不能机洗甩干也绝对不能暴晒，紫外线会让乳胶氧化掉渣，平时只洗外层枕套，枕芯脏了清水轻压洗净阴干就行。", False),
            ("pause", 620),
            ("user", "side_talk", "乐乐动画片看完这一集就把电视关了，去刷牙换睡衣，九点半准时上床。", False),
        ]),
        ("N282", "先问汇率换算再对同事说话", "ask_then_side", [
            ("user", "user_speech", "现在去新加坡玩，提前换多少新币现金够日常花？", False),
            ("assistant", "speech", "新加坡刷卡和移动支付很普及，两个人玩五天换三百新币现金备着吃熟食中心和小摊就足够，其余全刷全币种信用卡。", False),
            ("pause", 640),
            ("user", "side_talk", "老周走啦，楼下咖啡买一送一要不要顺手给你带杯热拿铁？无糖对吧。", False),
        ]),
        ("N283", "先问蓝牙断连排查再接快递电话", "ask_then_side", [
            ("user", "user_speech", "蓝牙鼠标连电脑老隔几分钟卡顿一下怎么排查？", False),
            ("assistant", "speech", "先在设备管理器里关掉蓝牙适配器的允许计算机关闭此设备以节约电源选项，再把附近插着的USB3.0硬盘换个口减少信号干扰。", False),
            ("pause", 620),
            ("user", "side_talk", "喂快递师傅啊，我这会儿在开会不方便接，帮我直接塞楼下丰巢柜就行，谢谢。", False),
        ]),
        ("N284", "插话收花盆后问多肉浇水", "side_then_ask", [
            ("user", "side_talk", "放飘窗最右边那块空位吧，底托垫上别把木台面洇湿了。", False),
            ("pause", 620),
            ("user", "user_speech", "对了，室内养多肉植物怎么看出它真的缺水了？", False),
            ("assistant", "speech", "用手轻轻捏一下最底下那圈老叶片，硬邦邦脆脆的就不缺水，摸着明显发软起皱再沿着盆边一次浇透，千万别往叶心积水。", False),
        ]),
        ("N285", "插话跟家人商量出游后问防晕车", "side_then_ask", [
            ("user", "side_talk", "明早七点半准时发车，晕车贴和保温壶你放副驾手套箱里方便拿。", False),
            ("pause", 620),
            ("user", "user_speech", "顺便问下，坐长途山路大巴怎么坐最不容易晕车？", False),
            ("assistant", "speech", "优先选前排靠窗位置视线望向远处地平线，出发前别空腹也别吃太油腻，上车后千万别低头刷手机，晕车贴提前半小时贴耳后效果最好。", False),
        ]),
    ]

    defs: List[Dict[str, Any]] = []
    for cid, title, txt in pure:
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "side_talk",
                "split": "train",
                "subtype": "pure_side_talk",
                "steps": _mk_steps([("user", "side_talk", txt, False)]),
            }
        )
    for cid, title, subtype, steps in with_asst:
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "side_talk",
                "split": "train",
                "subtype": subtype,
                "steps": _mk_steps(steps),
            }
        )
    assert len(defs) == 35
    return defs


def _build_idle_wait_defs() -> List[Dict[str, Any]]:
    """15 idle_wait clips (N286–N300) covering all 6 noise floors + ambience + hesitant self-mutter."""
    idle_specs = [
        ("N286", "纯数字静音空麦等待九秒", "pure_silence", None, 9200, None),
        ("N287", "纯数字静音短时等待十秒", "pure_silence", None, 10400, None),
        ("N288", "极静凌晨书房底噪九秒半", "room_only", -68.0, 9600, None),
        ("N289", "微弱新风系统底噪十秒", "room_only", -62.0, 10200, None),
        ("N290", "安静办公室午休底噪十秒半", "room_only", -58.0, 10600, None),
        ("N291", "白天室内冰箱运行底噪九秒半", "room_only", -52.0, 9800, None),
        ("N292", "临街开窗轻微背景底噪十秒", "room_only", -46.0, 10400, None),
        ("N293", "翻动文件夹与敲键盘等待", "ambience", -68.0, 10000, None),
        ("N294", "放瓷杯与轻微挪椅等待", "ambience", -62.0, 10600, None),
        ("N295", "撕快递胶带与轻咳等待", "ambience", -58.0, 10200, None),
        ("N296", "敲鼠标与深呼吸思考等待", "ambience", -52.0, 10800, None),
        ("N297", "写字沙沙声与翻页等待", "ambience", -46.0, 10400, None),
        ("N298", "压低嗓音犹豫找发票自语", "hesitation", -62.0, 10600, "嗯，先放着吧，等我找到单号再问"),
        ("N299", "起音半句突然想起事打住", "hesitation", -58.0, 10200, "哎我刚想问啥来着，哦算了记起来了"),
        ("N300", "低声核对清单碎碎念等待", "hesitation", -52.0, 11000, "不对呀，这页密码本怎么翻不见了"),
    ]
    defs: List[Dict[str, Any]] = []
    for cid, title, mode, nf, dur_ms, hes_txt in idle_specs:
        steps: List[V8S.V8Step] = []
        if hes_txt:
            steps.append(V8S.V8Step(role="user", kind="hesitation", text=hes_txt))
        defs.append(
            {
                "id": cid,
                "title": title,
                "family": "idle_wait",
                "split": "train",
                "idle_mode": mode,
                "noise_floor_db": nf,
                "target_duration_ms": dur_ms,
                "steps": steps,
                "subtype": mode,
            }
        )
    assert len(defs) == 15
    return defs


def build_v10_new_specs() -> List[V8S.V8ClipSpec]:
    raw_defs = (
        _build_open_qa_defs()
        + _build_barge_in_defs()
        + _build_backchannel_defs()
        + _build_side_talk_defs()
        + _build_idle_wait_defs()
    )
    assert len(raw_defs) == 200, f"Expected 200 new V10 scripts, got {len(raw_defs)}"

    specs: List[V8S.V8ClipSpec] = []
    # Stratified voice assignment per family so all 20 voices cover every family evenly
    fam_voice_cursor: Dict[str, int] = defaultdict(int)
    non_idle_nf_idx = 0

    for d in raw_defs:
        cid = d["id"]
        fam = d["family"]
        rng = V8S._stable_rng(f"v10_spec:{cid}")
        v_idx = fam_voice_cursor[fam]
        fam_voice_cursor[fam] += 1
        # Offset per family so voice-family pairing is well-mixed
        fam_offset = {"open_qa": 0, "barge_in": 4, "backchannel": 8, "side_talk": 12, "idle_wait": 16}[fam]
        voice = TRAIN_USER_VOICES_V10[(v_idx + fam_offset) % len(TRAIN_USER_VOICES_V10)]
        speed = SPEED_POOL_V10[rng.randrange(len(SPEED_POOL_V10))]
        pitch = PITCH_POOL_V10[rng.randrange(len(PITCH_POOL_V10))]

        if fam == "idle_wait":
            nf = d["noise_floor_db"]
            lead_ms = 0
            tail_ms = 0
            target_dur = int(d["target_duration_ms"])
            idle_mode = d["idle_mode"]
        else:
            nf = NOISE_FLOOR_LEVELS_DB[non_idle_nf_idx % len(NOISE_FLOOR_LEVELS_DB)]
            non_idle_nf_idx += 1
            # Uniformly within [1.2, 2.5] s lead and [1.8, 3.0] s tail
            lead_ms = rng.randint(1200, 2500)
            tail_ms = rng.randint(1800, 3000)
            target_dur = 0
            idle_mode = ""

        specs.append(
            V8S.V8ClipSpec(
                id=cid,
                title=d["title"],
                family=fam,
                split="train",
                user_voice=voice,
                user_speed=speed,
                user_pitch=pitch,
                assistant_voice=ASSISTANT_VOICE,
                steps=d["steps"],
                target_duration_ms=target_dur,
                idle_mode=idle_mode,
                noise_floor_db=nf,
                lead_silence_ms=lead_ms,
                tail_silence_ms=tail_ms,
                is_legacy_t=False,
                subtype=d.get("subtype", ""),
            )
        )
    return specs


def fetch_tts_cached_v10(
    req: SMB.TtsRequest,
    *,
    endpoint: str,
    cache_dir: Path,
    legacy_cache_dirs: Sequence[Path],
    api_model: Optional[str] = None,
    max_retries: int = 6,
) -> Tuple[Path, bool, float]:
    t0 = time.monotonic()
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = req.cache_key()
    mp3_path = cache_dir / f"{key}.mp3"
    if mp3_path.is_file() and mp3_path.stat().st_size > 256:
        return mp3_path, True, round(time.monotonic() - t0, 3)

    for leg_dir in legacy_cache_dirs:
        leg_mp3 = leg_dir / f"{key}.mp3"
        if leg_mp3.is_file() and leg_mp3.stat().st_size > 256:
            shutil.copy2(leg_mp3, mp3_path)
            return mp3_path, True, round(time.monotonic() - t0, 3)

    use_model = api_model or req.model
    if use_model == req.model:
        return V8S.fetch_tts_cached_v8(
            req,
            endpoint=endpoint,
            cache_dir=cache_dir,
            legacy_cache_dir=None,
            max_retries=max_retries,
        )

    # Fetch using alternate routing prefix (same underlying speech-2.8-hd engine) while storing under canonical cache key
    alt_req = SMB.TtsRequest(
        model=use_model,
        voice=req.voice,
        speed=req.speed,
        pitch=req.pitch,
        text=req.text,
    )
    alt_path, was_cached, dt = V8S.fetch_tts_cached_v8(
        alt_req,
        endpoint=endpoint,
        cache_dir=cache_dir,
        legacy_cache_dir=None,
        max_retries=max_retries,
    )
    if alt_path != mp3_path:
        shutil.copy2(alt_path, mp3_path)
        try:
            alt_path.unlink()
        except OSError:
            pass
    return mp3_path, was_cached, dt


def _chunk_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_fam: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"episodes": 0, "silent": 0, "speech_text": 0, "speech_cont": 0}
    )
    tot_sil = tot_st = tot_sc = 0
    for r in rows:
        f = str(r["family"])
        by_fam[f]["episodes"] += 1
        for c in r["chunks"]:
            if c["output"]["audio"]["kind"] == "silent":
                by_fam[f]["silent"] += 1
                tot_sil += 1
            elif c["output"].get("spoken_text"):
                by_fam[f]["speech_text"] += 1
                tot_st += 1
            else:
                by_fam[f]["speech_cont"] += 1
                tot_sc += 1
    tot = tot_sil + tot_st + tot_sc
    tot_spk = tot_st + tot_sc
    return {
        "episodes": len(rows),
        "total_chunks": tot,
        "silent_chunks": tot_sil,
        "spoken_chunks": tot_spk,
        "speech_text_chunks": tot_st,
        "speech_cont_chunks": tot_sc,
        "silent_chunk_ratio": round(tot_sil / max(1, tot), 4),
        "spoken_chunk_ratio": round(tot_spk / max(1, tot), 4),
        "speech_text_chunk_ratio": round(tot_st / max(1, tot), 4),
        "by_family": {
            f: {
                **v,
                "spoken": v["speech_text"] + v["speech_cont"],
                "silent_ratio": round(
                    v["silent"] / max(1, v["silent"] + v["speech_text"] + v["speech_cont"]), 4
                ),
            }
            for f, v in sorted(by_fam.items())
        },
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_strict_v10_leakage_audit(
    train_eps: Sequence[Dict[str, Any]],
    val_eps: Sequence[Dict[str, Any]],
    ood_test_jsonl: Path,
) -> Dict[str, Any]:
    audit = V8S.run_leakage_audit(train_eps, val_eps, ood_test_jsonl)
    # Extra check: ensure NONE of the 4 val voices or 2 OOD voices appear in train
    banned_for_train = set(FORBIDDEN_OOD_VOICES) | set(VAL_USER_VOICES)
    train_banned_hits: List[str] = []
    for ep in train_eps:
        uv = str(ep.get("user_voice", ""))
        for b in banned_for_train:
            if b in uv:
                train_banned_hits.append(f"{ep['episode_id']}:{uv}")
    if train_banned_hits:
        audit["violations"].append(f"train_banned_voice:{len(train_banned_hits)}")
        audit["violation_count"] = len(audit["violations"])
        audit["passed"] = False
    audit["banned_val_voices_checked_in_train"] = list(VAL_USER_VOICES)
    audit["train_banned_voice_hits"] = train_banned_hits
    # Extra check: unique episode_ids and no v6 episodes
    tr_ids = [str(ep["episode_id"]) for ep in train_eps]
    dup_ids = [k for k, v in Counter(tr_ids).items() if v > 1]
    if dup_ids:
        audit["violations"].append(f"duplicate_train_episode_id:{dup_ids[:5]}")
        audit["violation_count"] = len(audit["violations"])
        audit["passed"] = False
    non_mm = [eid for eid in tr_ids if not (eid.startswith("train_N") or eid.startswith("train_T"))]
    if non_mm:
        audit["violations"].append(f"non_minimax_episode:{non_mm[:5]}")
        audit["violation_count"] = len(audit["violations"])
        audit["passed"] = False
    audit["v6_episodes_count"] = 0
    return audit


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", type=str, default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument(
        "--api-model",
        type=str,
        default=None,
        help="Optional Magpie route override (e.g. devnas/minimax-design/speech-2.8-hd) preserving canonical cache keys",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--v9-pure-dataset-dir", type=Path, default=DEFAULT_V9_PURE_DATASET_DIR)
    parser.add_argument("--v8-dir", type=Path, default=DEFAULT_V8_DIR)
    parser.add_argument("--e01-e10-test-jsonl", type=Path, default=DEFAULT_E01_E10_TEST_JSONL)
    parser.add_argument("--lfm3-model-dir", type=Path, default=DEFAULT_LFM3_MODEL_DIR)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--codec-mode", choices=("real", "smoke"), default="real")
    args = parser.parse_args(argv)

    t_start = time.monotonic()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tts_cache_dir = out_dir / "tts_cache"
    wavs_dir = out_dir / "wavs"
    audio_cache_dir = out_dir / "audio_cache"
    staging_dir = out_dir / "_staging_project"
    audio_cache_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Build 200 brand-new V10 clip specs (N101–N300)
    specs = build_v10_new_specs()
    fam_hist = Counter(s.family for s in specs)
    voice_hist = Counter(s.user_voice for s in specs)
    print(
        f"[v10] Built {len(specs)} new train specs: {dict(fam_hist)} | "
        f"distinct new user voices={len(voice_hist)}",
        flush=True,
    )

    # Step 2: Deduplicate & synthesize all TTS segments (concurrency <= 3 + backoff)
    unique_reqs: Dict[str, SMB.TtsRequest] = {}
    for spec in specs:
        for step in spec.steps:
            req = V8S._tts_req_for_step(spec, step, args.model)
            if req is not None:
                unique_reqs[req.cache_key()] = req

    max_workers = min(3, max(1, int(args.concurrency)))
    print(
        f"[v10] Unique TTS segments: {len(unique_reqs)} (concurrency={max_workers}, cache={tts_cache_dir})",
        flush=True,
    )
    t_tts0 = time.monotonic()
    mp3_by_key: Dict[str, Path] = {}
    fetched_count = 0
    cached_count = 0
    done_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                fetch_tts_cached_v10,
                req,
                endpoint=args.endpoint,
                cache_dir=tts_cache_dir,
                legacy_cache_dirs=DEFAULT_LEGACY_CACHE_DIRS,
                api_model=args.api_model,
            ): (key, req)
            for key, req in unique_reqs.items()
        }
        for fut in as_completed(futs):
            key, _ = futs[fut]
            mp3_path, was_cached, _ = fut.result()
            mp3_by_key[key] = mp3_path
            done_count += 1
            if was_cached:
                cached_count += 1
            else:
                fetched_count += 1
            if done_count % 50 == 0 or done_count == len(unique_reqs):
                print(
                    f"[tts {done_count}/{len(unique_reqs)}] fetched={fetched_count} "
                    f"cached={cached_count} elapsed={time.monotonic() - t_tts0:.1f}s",
                    flush=True,
                )

    tts_elapsed_s = round(time.monotonic() - t_tts0, 2)
    print(
        f"[v10] TTS done: total={len(unique_reqs)}, fetched={fetched_count}, "
        f"cached={cached_count}, elapsed={tts_elapsed_s}s",
        flush=True,
    )

    # Decode all MP3s to 24 kHz float64
    tts_audio_by_key: Dict[str, np.ndarray] = {
        key: SMB.decode_mp3_to_f32_24k(p) for key, p in mp3_by_key.items()
    }

    # Step 3: Assemble stereo 24 kHz WAVs + isolated staging StudioProject + QC + LiquidCodec
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    project = StudioProject(staging_dir)
    contract = C.DuplexContract.canonical()
    contract_path = contract.write_json_file(out_dir / "contract.json")

    new_train_eps: List[Dict[str, Any]] = []
    clip_summaries: List[Dict[str, Any]] = []
    total_blockers = 0
    total_warnings = 0

    t_comp0 = time.monotonic()
    for idx, spec in enumerate(specs, 1):
        assembled = V8S.assemble_v8_clip(spec, tts_audio_by_key, model=args.model, wavs_dir=wavs_dir)

        rec_id = f"rec_mmv10_{spec.id.lower()}"
        clip_id = f"clip_mmv10_{spec.id.lower()}"
        slug = sanitize_slug(f"{spec.id}_{spec.family}_{spec.title}", fallback=rec_id)
        dst_wav = project.raw_audio_dir / f"{rec_id}_{slug}.wav"
        shutil.copy2(assembled.wav_path, dst_wav)

        chs, sr = read_wav_channels_f32(dst_wav)
        est_floor_db, est_snr_db, est_scene = estimate_recording_acoustics(chs[0], sr)

        rec = SourceRecording(
            id=rec_id,
            name=f"{spec.id}_{spec.family}_{spec.title}",
            channel_layout="stereo_lr",
            primary_rel_path=str(dst_wav.relative_to(project.root).as_posix()),
            acoustic_scene=est_scene,
            noise_floor_dbfs=est_floor_db,
            snr_db=est_snr_db,
            swap_channels=False,
            sample_rate=sr,
            channels=len(chs),
            duration_ms=assembled.duration_ms,
            sha256=file_sha256(dst_wav),
            cluster_id=f"minimax_v10_{spec.id}",
            user_speaker_id=f"minimax_{spec.user_voice}",
            assistant_speaker_id=f"minimax_{spec.assistant_voice}",
            locked_split="train",
            notes=(
                f"minimax-v10-scale; id={spec.id}; family={spec.family}; split=train; "
                f"voice={spec.user_voice}; speed={spec.user_speed}; pitch={spec.user_pitch}; "
                f"noise_floor_db={spec.noise_floor_db}"
            ),
        )
        project.save_recording(rec)

        clip = DuplexClip(
            id=clip_id,
            title=f"{spec.id}｜{spec.title}",
            recording_id=rec.id,
            source_start_ms=0,
            source_end_ms=assembled.duration_ms,
            leading_noise_prepend_ms=0,
            leading_noise_mode="none",
            review_status="draft",
            locked_split="train",
            topic=f"mmv10_{spec.id}_{sanitize_slug(spec.title)}",
            primary_family_override=spec.family,
            track_spans=assembled.track_spans,
            events=assembled.events,
            notes=f"minimax-v10-scale; id={spec.id}; subtype={spec.subtype}",
        )
        project.save_clip(clip, actor="agent:minimax_v10", reason="v10_scale_synth")

        qc = evaluate_clip_qc(project, clip)
        n_blk = len(qc.get("blockers", []))
        n_wrn = len(qc.get("warnings", []))
        total_blockers += n_blk
        total_warnings += n_wrn
        if not qc["passed"]:
            raise RuntimeError(
                f"QC FAILED for {spec.id}: {json.dumps(qc['blockers'], ensure_ascii=False)}"
            )

        ep_id = f"train_{spec.id}_{spec.family}"
        ep, _ = compile_clip_to_episode(
            project,
            clip,
            split="train",
            episode_id=ep_id,
            codec_mode=args.codec_mode,
            out_audio_cache_dir=audio_cache_dir,
            model_dir=args.lfm3_model_dir,
            device=args.device,
            enforce_qc=True,
            contract=contract,
        )
        ep["user_speed"] = spec.user_speed
        ep["user_pitch"] = spec.user_pitch
        ep["configured_noise_floor_db"] = spec.noise_floor_db
        ep["subtype"] = spec.subtype
        new_train_eps.append(ep)

        clip_summaries.append(
            {
                "id": spec.id,
                "episode_id": ep_id,
                "title": spec.title,
                "family": spec.family,
                "subtype": spec.subtype,
                "split": "train",
                "user_voice": spec.user_voice,
                "user_speaker_id": f"minimax_{spec.user_voice}",
                "user_speed": spec.user_speed,
                "user_pitch": spec.user_pitch,
                "configured_noise_floor_db": spec.noise_floor_db,
                "lead_silence_ms": spec.lead_silence_ms,
                "tail_silence_ms": spec.tail_silence_ms,
                "duration_ms": assembled.duration_ms,
                "chunks": len(ep["chunks"]),
                "qc_passed": qc["passed"],
                "qc_blockers": n_blk,
                "qc_warnings": [w["code"] for w in qc.get("warnings", [])],
                "est_floor_db": est_floor_db,
                "est_snr_db": est_snr_db,
            }
        )
        if idx % 20 == 0 or idx == len(specs):
            print(
                f"[compile {idx}/{len(specs)}] blockers={total_blockers} warnings={total_warnings} "
                f"elapsed={time.monotonic() - t_comp0:.1f}s",
                flush=True,
            )

    compile_elapsed_s = round(time.monotonic() - t_comp0, 2)
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    # Step 4: Merge with existing 91 pure MiniMax train episodes + frozen 20 val episodes
    v9_train_eps = _load_jsonl(args.v9_pure_dataset_dir / "train_v9_pure.jsonl")
    val_eps = _load_jsonl(args.v8_dir / "val.jsonl")
    assert len(v9_train_eps) == 91, f"Expected 91 v9 pure train eps, got {len(v9_train_eps)}"
    assert len(val_eps) == 20, f"Expected 20 val eps, got {len(val_eps)}"

    # Symlink audio_cache WAVs for the 91 existing train + 20 val episodes
    linked_legacy = 0
    for ep in v9_train_eps + val_eps:
        rel = ep["audio_in_wav"]
        src = (args.v8_dir / rel).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Missing legacy audio wav: {src}")
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(src, dst)
        linked_legacy += 1

    all_train_eps = list(v9_train_eps) + list(new_train_eps)
    assert len(all_train_eps) == 291, f"Expected 291 combined train eps, got {len(all_train_eps)}"

    train_v10_path = out_dir / "train_v10_pure.jsonl"
    train_v10_path.write_text(
        "\n".join(json.dumps(ep, ensure_ascii=False) for ep in all_train_eps) + "\n",
        encoding="utf-8",
    )
    train_link = out_dir / "train.jsonl"
    if train_link.is_symlink() or train_link.exists():
        train_link.unlink()
    os.symlink("train_v10_pure.jsonl", train_link)

    val_path = out_dir / "val.jsonl"
    val_path.write_text(
        "\n".join(json.dumps(ep, ensure_ascii=False) for ep in val_eps) + "\n",
        encoding="utf-8",
    )

    # Step 5: Strict 3-way zero-leakage audit across train (291) / val (20) / OOD E01–E10 (10)
    leakage = run_strict_v10_leakage_audit(all_train_eps, val_eps, args.e01_e10_test_jsonl)
    leakage_path = out_dir / "leakage_audit.json"
    leakage_path.write_text(json.dumps(leakage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not leakage["passed"]:
        raise RuntimeError(f"LEAKAGE AUDIT FAILED: {json.dumps(leakage, ensure_ascii=False)}")

    # Step 6: Compute full dataset stats & write manifest.json
    tr_stats = _chunk_stats(all_train_eps)
    new_stats = _chunk_stats(new_train_eps)
    va_stats = _chunk_stats(val_eps)

    nf_hist: Dict[str, int] = {}
    for c in clip_summaries:
        k = "-inf" if c["configured_noise_floor_db"] is None else f"{c['configured_noise_floor_db']:.0f}dBFS"
        nf_hist[k] = nf_hist.get(k, 0) + 1

    manifest = {
        "format": contract.format,
        "version": contract.version,
        "mode": args.codec_mode,
        "text_pacing": "native_6_12",
        "chunk_ms": contract.chunk_ms,
        "model": args.model,
        "endpoint": args.endpoint,
        "contract_file": contract_path.name,
        "leakage_audit_file": leakage_path.name,
        "leakage_passed": leakage["passed"],
        "qc_passed_count": sum(1 for c in clip_summaries if c["qc_passed"]),
        "qc_total_count": len(clip_summaries),
        "qc_total_blockers": total_blockers,
        "qc_total_warnings": total_warnings,
        "tts_stats": {
            "unique_segments": len(unique_reqs),
            "fetched": fetched_count,
            "cached": cached_count,
            "elapsed_seconds": tts_elapsed_s,
        },
        "compile_elapsed_seconds": compile_elapsed_s,
        "total_elapsed_seconds": round(time.monotonic() - t_start, 2),
        "voice_pools": {
            "v10_new_train_20": list(TRAIN_USER_VOICES_V10),
            "all_train_distinct": leakage["user_voices_by_split"]["train"],
            "val_disjoint_4": list(VAL_USER_VOICES),
            "assistant": ASSISTANT_VOICE,
            "forbidden_ood_2": list(FORBIDDEN_OOD_VOICES),
        },
        "new_200_noise_floor_distribution": nf_hist,
        "legacy_audio_symlinks": linked_legacy,
        "splits": {
            "train_v10_pure_291": {
                **tr_stats,
                "path": train_v10_path.name,
                "sha256": hashlib.sha256(train_v10_path.read_bytes()).hexdigest(),
            },
            "new_v10_200_only": new_stats,
            "val_20": {
                **va_stats,
                "path": val_path.name,
                "sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
            },
        },
        "clips_new_200": clip_summaries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[v10] COMPLETE: 200/200 new QC pass (blockers={total_blockers}, warnings={total_warnings}), "
        f"leakage_passed={leakage['passed']}, train={len(all_train_eps)} eps "
        f"(total_chunks={tr_stats['total_chunks']:,}, silent={tr_stats['silent_chunk_ratio']*100:.2f}%, "
        f"spoken={tr_stats['spoken_chunk_ratio']*100:.2f}%), "
        f"val={len(val_eps)} eps, elapsed={manifest['total_elapsed_seconds']}s -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
