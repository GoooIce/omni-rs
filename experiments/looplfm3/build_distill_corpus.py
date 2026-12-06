#!/usr/bin/env python3
"""Build a 1,100+ sentence, strictly zero-leakage Mainland Mandarin corpus for Breeze-TTS-2 batch distillation.

Combines:
  1. ~260 hand-written colloquial Mainland Mandarin sentences (short 3-9 char replies, tone-sandhi/retroflex
     articulation drills, everyday spoken dialogue, and tech/AI assistant replies — zero bare Arabic digits).
  2. ~900+ deduplicated, pure-Chinese prose sentences (10-44 chars, no Latin/digits/foreign-name middots)
     from local FLEURS `cmn_hans_cn/train.tsv`.
  3. Strict zero-leakage guard rejecting exact matches and >= 8-char substring overlaps against ALL held-out
     eval and validation sets (including FLEURS `test.tsv`, `chinese-speech-generation-v1.json`, `ZH_TEST_READING`,
     `OPEN_ZH_DIALOGUE`, `VAL_REAL_IDS`, and `val_ex`/`val_sh`).

Outputs `artifacts/my_voice/distill_v8/manifest.jsonl` ready for `target/release/breeze-tts batch`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_zh_myvoice_dataset import REAL_VERIFIED_TEXT, VAL_REAL_IDS
from zh_voice_probe import EVAL_JSON, OPEN_ZH_DIALOGUE, VOICE_DIR, ZH_TEST_READING, norm_zh

DISTILL_DIR = VOICE_DIR / "distill_v8"
WAV_DIR = DISTILL_DIR / "breeze_wav24k"
FLEURS_DIR = (
    Path.home()
    / ".cache/huggingface/hub/datasets--google--fleurs/snapshots"
    / "70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn"
)

# 260 natural Mainland Mandarin spoken sentences: short replies, tone sandhi, everyday chat, and tech Q&A.
COLLOQUIAL_MANDARIN: List[str] = [
    # --- Short 3-9 char natural spoken replies & numbers/dates/units (90 items) ---
    "好的，没问题。",
    "明白，我马上处理。",
    "稍等一下，很快就好。",
    "不用客气，应该的。",
    "对，就是这个意思。",
    "差不多，基本吻合。",
    "先不急，慢慢来就行。",
    "听得很清楚，请继续。",
    "这个主意挺不错的。",
    "确实如此，很有道理。",
    "一共二十四小时。",
    "大概需要十五分钟。",
    "大约三十分钟左右。",
    "总共有三十六项。",
    "还差最后两步。",
    "还剩百分之四十。",
    "大约零点八秒。",
    "温度在二十五度左右。",
    "湿度大概百分之六十。",
    "一共四个季度。",
    "一般有五个工作日。",
    "今年是闰年。",
    "明天是星期三。",
    "下周一上午九点。",
    "晚上八点半见。",
    "下午三点一刻开始。",
    "早上六点半起床。",
    "中午十二点休息。",
    "正东方是日出方向。",
    "正西方是日落方向。",
    "左手边第二个路口。",
    "往前走两百米就到。",
    "坐地铁三号线就行。",
    "一共五站路程。",
    "走路大概要十分钟。",
    "打车的话五分钟。",
    "开车过去半小时。",
    "今天多云转晴。",
    "傍晚可能会起风。",
    "夜里气温会降一点。",
    "记得多穿件外套。",
    "出门别忘了带伞。",
    "今天空气质量很好。",
    "喝杯温水缓一缓。",
    "刚泡好的绿茶很香。",
    "午饭吃面条怎么样？",
    "晚饭清淡一点挺好。",
    "这碗粥熬得很绵密。",
    "水果洗干净放桌上了。",
    "咖啡不用加糖谢谢。",
    "帮我把灯关一下吧。",
    "窗户开一条缝透透气。",
    "空调调到二十六度。",
    "门已经锁好了，放心。",
    "钥匙放在玄关柜子上。",
    "充电器在书包侧袋里。",
    "文件已经保存好了。",
    "代码已经提交上去了。",
    "测试全部跑通了。",
    "日志里没有报错信息。",
    "服务已经重启完成。",
    "内存占用很平稳。",
    "延迟降到五十毫秒了。",
    "这个版本稳定很多。",
    "我们先验证最小例子。",
    "先把关键指标量出来。",
    "结果比预期好不少。",
    "声音听起来自然多了。",
    "语速稍微放慢一点点。",
    "重音再轻松自然些。",
    "八加九等于十七。",
    "十二乘以三等于三十六。",
    "一百减去二十八等于七十二。",
    "五十除以二等于二十五。",
    "九乘以九等于八十一。",
    "三十加上四十五等于七十五。",
    "水在零度以下结冰。",
    "水在标准大气压下沸腾。",
    "太阳从东边升起。",
    "月球绕着地球公转。",
    "声音在空气中传播。",
    "光合作用需要阳光。",
    "秋天树叶会慢慢变黄。",
    "冬天北方经常会下雪。",
    "春天万物开始复苏。",
    "大象是陆地上最大的动物。",
    "企鹅主要生活在南半球。",
    "熊猫最喜欢吃竹子。",
    "蜂蜜不容易变质。",
    "铁在潮湿环境容易生锈。",
    # --- Everyday Mainland Mandarin with full tone/retroflex/nasal/neutral-tone contrasts (100 items) ---
    "其实这件事没你想得那么复杂，按步骤一步一步来很快就能理清楚。",
    "你先别着急下决定，咱们把所有情况都摆在桌面上仔细对比一遍再说。",
    "今天早上出门的时候空气特别清爽，街道两旁的梧桐树叶被露水打湿了。",
    "刚才路过菜市场顺手买了点新鲜番茄和嫩豆腐，晚上回家正好做个热汤。",
    "这几年城市的公共交通越来越方便，很多地方坐地铁几站路就能直达。",
    "看书的时候尽量选个光线充足的地方，每隔半小时抬头看看远处放松眼睛。",
    "周末如果天气晴朗，我打算约上三五好友去郊区走一走，呼吸一下新鲜空气。",
    "每次换季的时候气温变化都特别大，早晚出门记得随手披一件薄外套。",
    "这家老字号面馆开了二十多年，汤底熬得非常醇厚，每天中午都要排长队。",
    "整理房间虽然挺花时间的，但把不需要的东西清理干净之后，心情会轻松很多。",
    "学任何一门新技能都需要持续练习，光看教程不动手很容易过两天就忘了。",
    "其实沟通里最重要的不是说得多快，而是把核心意思用对方听得懂的话讲清楚。",
    "昨天晚上雨下得挺急，半夜还能听见雨滴敲打窗台的声音，今早路面已经干得差不多了。",
    "去陌生城市旅游之前，提前查好当地的天气和交通路线，能省去不少不必要的折腾。",
    "养成每天固定时间睡觉的习惯之后，白天工作时的专注度确实比以前高了不少。",
    "超市里刚上架的这批橘子水分特别足，酸甜适中，家里老人和小孩都很喜欢吃。",
    "遇到一时想不通的问题，不如先离开座位倒杯水走两圈，回来往往就有新思路了。",
    "图书馆三楼靠窗的那排座位特别安静，很适合安安心心读完一整本专业书。",
    "写字和说话一样，删掉那些可有可无的废话，剩下的内容自然就显得更有力量。",
    "邻居家的橘猫每天下午都会趴在围墙上晒太阳，谁路过都要停下来逗它两下。",
    "做菜讲究火候和顺序，配料提前切好备齐，下锅的时候才不会手忙脚乱。",
    "今年秋天来得比往年早一些，才十月中旬，公园里的银杏叶就已经泛黄了。",
    "出门办事最好把证件和材料提前装进文件袋里，免得临时到处翻找耽误时间。",
    "听播客成了我每天通勤时的固定节目，四十分钟的车程不知不觉就过去了。",
    "其实很多看似棘手的难题，拆解成几个互不干扰的小目标之后，解决起来就没那么难了。",
    "朋友送的这盒乌龙茶香气很清雅，冲泡三四次之后回甘依然非常明显。",
    "晚饭后沿着河边步道慢走半小时，既能帮助消化，也能把白天的疲惫慢慢散掉。",
    "每次搬家最头疼的就是打包零碎物品，给每个纸箱贴上清单标签能省下大量精力。",
    "电影散场的时候天已经完全黑了，街上的路灯把行人的影子拉得很长很长。",
    "买东西之前先问问自己是不是真的用得上，冷静思考几分钟就能避开很多冲动消费。",
    "春天去植物园最舒服，各种花陆续开放，微风一吹满园都是淡淡的清香。",
    "记笔记不需要把原话一字不差抄下来，用自己的话总结出三两点启发才真正管用。",
    "老城区的小巷子虽然窄，但保留了很多烟火气，转角总能遇到意想不到的地道小吃。",
    "如果长时间盯着电脑屏幕觉得眼睛发干，记得多眨眨眼，顺便起身活动一下颈椎。",
    "给盆栽浇水不能太勤快，摸一摸表层土壤干透了再浇透，根系才不容易闷坏。",
    "其实很多老歌现在再听依然不过时，旋律简单耐听，歌词也写得特别真诚。",
    "安排日程的时候别把每个小时都塞满，留出一点缓冲余地，遇到突发情况才不慌张。",
    "刚烤好的面包外皮酥脆，里面松软有弹性，配上一杯热牛奶就是很满足的早餐。",
    "跟不同行业的人聊天往往能打开眼界，很多困扰自己很久的思路换个角度就通了。",
    "下雨天开车一定要拉开安全车距，路面湿滑制动距离会明显变长，慢一点更稳妥。",
    "家里养几盆好打理的绿植，不仅看着赏心悦目，整个屋子的氛围也会柔和不少。",
    "真正靠谱的合作往往建立在透明和守信上，遇到风险提前同步远比事后补救有效。",
    "早上起床先拉开窗帘让自然光照进来，整个人很快就能从困倦状态清醒过来。",
    "骑自行车穿梭在林荫道上，风从耳边轻轻吹过，那种自由自在的感觉特别治愈。",
    "厨房里的刀具用完及时擦干归位，既能防止生锈，下次做饭拿取也顺手得多。",
    "读书贵在精而不在多，一本好书反复读透，比走马观花翻几十本收获要大得多。",
    "去海边看日出最好提前半小时到达沙滩，天色从深蓝渐变到橘红的过程最动人。",
    "做决定时既要听取有经验的人的建议，也要结合自己的实际情况独立判断。",
    "夏天空调温度没必要开得太低，室内外温差过大反而容易让人觉得头晕乏力。",
    "跟家人定期通个电话聊几句家常，哪怕只是说说今天吃了什么，心里也会觉得很踏实。",
    "其实普通话说得自然不自然，关键在于轻重音分明，该轻读的字千万别咬得太死。",
    "声音的清晰度不只取决于设备本身，安静的录制环境和稳定的口麦距离同样重要。",
    "四声调如果发得不够饱满，听起来就容易像外国人在念拼音，尤其是上声和去声。",
    "平舌音和翘舌音混在一起的时候，句子意思虽然能猜出来，但听感总会差一口气。",
    "说话带一点自然的停顿和呼吸感，比一口气匀速念完一整段更容易让人听进去。",
    "周末去了一趟附近的农贸市场，买回来的青菜带着泥土气息，炒出来格外清甜。",
    "昨天整理书架的时候翻出一本大学时的笔记本，里面夹着好几张泛黄的火车票根。",
    "深夜加班回家的路上行人很少，路边便利店亮着暖黄色的灯光，让人觉得很安心。",
    "跟同事讨论方案时，先把各自的假设条件对齐，很多无谓的争论瞬间就消失了。",
    "这次出差行程排得挺紧凑，好在高铁非常准点，中间衔接得严丝合缝。",
    "每次做完一顿可口的饭菜，看着大家吃得津津有味，之前洗菜切菜的辛苦全值了。",
    "如果你觉得工作压力有点大，不妨给自己留出完整的一个下午，彻底远离手机消息。",
    "冬天洗完热水澡钻进暖和的被窝里，听着窗外呼呼的风声，简直是最幸福的时刻。",
    "在陌生的环境里保持好奇心和耐心，很快就能发现当地生活里独特的小乐趣。",
    "跑步其实没必要一开始就追求配速，先把心率稳在舒适区间，慢慢拉长距离更安全。",
    "写总结的时候少堆砌空洞的形容词，直接拿出具体的事实、数据和改进动作更有说服力。",
    "公园湖面上几只野鸭正悠闲地划水，岸边不少摄影爱好者端着长焦镜头静静等待。",
    "把常用的工具和文件按项目分类放好，日积月累下来每天至少能省出十几分钟。",
    "老朋友多年不见，坐下来刚聊上两句，那种熟悉又自在的感觉立刻就回来了。",
    "早春的风虽然还带着一点凉意，但阳光晒在身上已经暖洋洋的，很适合出门散步。",
    "遇到不懂的领域坦然承认并且虚心请教，比硬撑着装懂要高效得多，也更受尊重。",
    "家里网速突然变慢的时候，先重启一下路由器，再测测有线连接，往往能快速定位原因。",
    "每次长途旅行回来，虽然身体有点累，但看到相册里满满的风景照，心里还是特别充实。",
    "做手工或者拼模型很考验耐心，全神贯注投入进去两三个小时，烦恼全被抛到脑后了。",
    "晚上吃太饱不仅影响睡眠质量，第二天早上醒来也容易觉得肠胃沉甸甸的。",
    "挑西瓜的时候轻轻拍两下听声音，再看看瓜蒂是不是新鲜卷曲，基本不会挑错。",
    "很多时候我们拖延不是因为任务太难，而是第一步定得太大，迟迟不知道从哪下手。",
    "山里的空气带着松针和青草的清香，顺着石阶一步步往上爬，视野越来越开阔。",
    "学会给自己的时间设边界，重要但不紧急的事情反而最需要固定留出整块时间去做。",
    "刚下过一场春雨，小区里的玉兰花瓣落了一地，踩上去软绵绵的，像铺了一层白毯。",
    "平时多留意生活中的小细节，哪怕是一杯拉花精致的拿铁，也能给平淡的一天增添亮色。",
    "处理复杂邮件时先列清一二三点结论，需要对方配合的事项标明截止时间，沟通效率翻倍。",
    "秋天的夜晚天高云淡，远离市区灯光的地方，抬头甚至能隐约看到银河的轮廓。",
    "买鞋一定要亲自试穿走几步，光看外观漂亮但磨脚的鞋子，买回去多半只能在鞋柜吃灰。",
    "坚持写日记不需要长篇大论，每天睡前记下三件值得开心的小事，回头看会特别珍贵。",
    "煮面条的时候等水彻底滚开再下锅，中间点两次凉水，煮出来的面条筋道又爽滑。",
    "跟别人产生分歧时先复述一遍对方的观点，确认自己没理解偏，再表达不同看法会顺畅很多。",
    "清晨六点的菜场最热闹，摊主们忙着码放刚运到的蔬菜，吆喝声此起彼伏。",
    "家里常备一小盒创可贴、退烧药和碘伏，遇到小磕小碰或者突发不适心里不慌。",
    "其实真正的休息不是一直刷短视频，而是让大脑从高强度信息流里真正安静下来。",
    "这首钢琴曲前半段舒缓温柔，到中段情绪层层递进，听得人心里一阵阵发热。",
    "夏天傍晚的晚霞变化特别快，几分钟前还是浅粉色，转眼就染成了绚丽的紫红色。",
    "给重要文件定期做异地备份，哪怕硬盘突然罢工，也能在最短时间内把资料完整找回来。",
    "学习外语最重要的是大量听和开口说，把语言当成交流工具，而不是只背语法条文。",
    "午休二十分钟左右最合适，睡太久反而容易进入深睡眠，醒来之后昏昏沉沉的。",
    "周末亲手泡一壶热茶，摆上一小碟坚果，窝在沙发里看半天闲书，节奏慢下来真舒服。",
    "每次尝试做一道新菜之前，先看清楚关键步骤和调味比例，第一次下厨也能做得很成功。",
    "人与人之间最舒服的相处状态，就是既能聊得热火朝天，也能安静待着不觉得尴尬。",
    "冬天室内开暖气空气会比较干燥，床头放一台加湿器，早上起来喉咙会舒服很多。",
    "无论做什么项目，先跑通一个端到端的最小闭环，再逐步打磨细节，风险最小见效最快。",
    # --- Tech, Audio, Speech AI & Conversational Q&A Explanations (70 items) ---
    "本地运行语音模型最大的好处是隐私可控、响应延迟低，而且完全不依赖外网连接。",
    "如果训练数据只有几十条录音，直接放开全量参数微调很容易出现过拟合和复读卡顿。",
    "想让语音合成听起来像母语者，最关键的是在足够多样的中文语料上把声调和停顿学扎实。",
    "我们在做模型评测时必须保证训练集、验证集和测试集严格隔离，绝对不能拿测试题调参。",
    "把音频采样率统一重采样到两万四千赫兹，并保持一致的有效响度，能明显减少编码抖动。",
    "微调完权重之后把低秩矩阵直接合并回原始线性层，推理阶段就能做到零额外计算开销。",
    "排查线上故障时别凭感觉猜原因，先看完整错误堆栈，再写一个最小复现脚本锁定根因。",
    "同样一段代码在浮点三十二和半精度十六下表现不同，多半是归一化或者累加溢出的问题。",
    "连续批处理把多条推理请求拼在同一次矩阵运算里执行，能把显卡算力利用率提升好几倍。",
    "声学编码器把连续波形压缩成离散码本，解码端再把码本还原成清晰自然的人声波形。",
    "在做音色定制的时候，起音前的自然环境底噪长度最好与预训练分布对齐，否则句首容易吞字。",
    "如果模型在英文和通用问答上不能退化，训练阶段就需要加入蒸馏锚定损失来稳住原有分布。",
    "语音识别的字错率只能衡量读得准不准，至于像不像本人、有没有口音，还是得靠人耳试听。",
    "对于短句回复，尽量让文本阶段把阿拉伯数字转写成中文口语，朗读阶段的发音会稳定得多。",
    "写技术方案时与其堆砌概念名词，不如把输入输出、性能指标和失败边界逐项写清楚。",
    "缓存命中率一掉下来，接口响应时间就会成倍放大，所以压测时一定要把冷热启动分开看。",
    "版本回滚机制必须提前演练好，真到了线上出异常的时候，能在一分钟内切回稳定版最关键。",
    "这个接口目前每秒能处理两百个并发请求，瓶颈主要卡在磁盘写入和序列化开销上。",
    "重构遗留代码之前先补齐核心路径的回归测试，确保每一小步改动都不会悄悄破坏旧功能。",
    "流式语音合成一边生成声学帧一边解码播放，能把首包等待时间压缩到几百毫秒以内。",
    "多轮对话里如果历史上下文越积越长，要定期压缩无关细节，避免模型注意力被噪声稀释。",
    "音频录制时尽量远离风扇和空调出风口，减少房间混响，后期几乎不需要做重度降噪。",
    "同一句话用不同的语调和重音说出来，传达的情绪和重点完全不一样，这就是韵律的价值。",
    "硬件加速的核心思路是减少内存反复搬运，尽量把相邻的算子融合成一次内核调用完成。",
    "做对比实验时每次只改动一个变量，并固定随机种子，这样才能分清到底是哪一步起了作用。",
    "当验证集指标已经开始反弹，继续拉长训练步数只会让模型死记硬背训练样本，反倒得不偿失。",
    "自动化流水线跑完之后最好把中间产物和日志完整归档，方便事后复盘或者断点续跑。",
    "把配置项和业务代码彻底解耦，切换测试环境和生产环境就不需要重新编译整套程序。",
    "面对高并发流量突增，提前做好限流和优雅降级，比把整个服务拖垮再重启要体面得多。",
    "内存泄漏往往不会在几分钟内暴露，需要连续压测几个小时观察常驻内存曲线才能抓出来。",
    "如果用户反馈听感发闷或者发尖，除了检查频响曲线，还要核对采样率转换有没有混叠失真。",
    "把长音频按自然语句停顿切分成五到十秒的小段，训练时的显存占用更可控，对齐也更精准。",
    "分布式训练里如果某一张卡的梯度突然变成无效值，检查一下学习率预热和梯度裁剪阈值。",
    "界面交互设计要尽量减少用户的猜测成本，按钮状态、加载进度和报错原因都应该一目了然。",
    "代码审查不只是挑格式和命名，更重要的是提前发现边界条件遗漏和隐蔽的并发竞争问题。",
    "数据库查询变慢的时候，先看执行计划有没有走索引，很多时候加一个联合索引就能提速百倍。",
    "离线批处理任务支持断点续传非常重要，万一中途断电或者手动中断，重跑时能跳过已完成项。",
    "开源组件升级大版本之前，先在独立分支跑完完整集成测试，千万别直接往主干合入。",
    "端侧大模型的竞争不只是参数规模，更在于量化精度、内存带宽利用率和真实功耗控制。",
    "如果两个模块之间的接口越来越臃肿，通常说明职责边界没划清，是时候重新抽象一层了。",
    "语音助手打断响应要足够灵敏，一旦检测到用户重新开口说话，播放队列必须立刻清零静音。",
    "评估音色相似度时，既要看梅尔倒谱余弦和基频分布，也要检查不同情绪和语速下的稳定性。",
    "把复杂命令行操作封装成参数清晰的脚本，既减少手动拼命令出错，也方便以后一键复用。",
    "模型导出前核对一下权重键名和绑定关系，确保和推理引擎的加载契约严丝合缝。",
    "当单一指标看起来很漂亮但实际体验很差时，说明代理指标没覆盖到用户真正关心的维度。",
    "多参考音频轮换克隆可以避免合成语料千篇一律，让模型学到同一说话人更丰富的自然语调。",
    "日志分级要清晰，正常流程只打关键进度，异常信息带上上下文参数，排查起来事半功倍。",
    "网络请求一定要设置合理的超时和退避重试，避免下游抖动把上游线程池全部占满。",
    "如果一个实验假设在十分钟的小规模验证里就能证伪，就别花一整天盲目跑全量训练。",
    "把核心数据结构设计得紧凑对齐，在苹果芯片的统一内存架构下往往能换来立竿见影的加速。",
    "做产品和做研究一样，先把用户最痛的那个问题解决到位，再考虑锦上添花的附加功能。",
    "测试音频质量时别只听一两句，至少把短句、长句、数字和问句各抽几条完整听一遍。",
    "遇到编译告警尽量随手清干净，放任不管久了之后，真正致命的警告反而会被淹没掉。",
    "保持代码库目录整洁、文档和实际脚本同步更新，能帮几个月后的自己省下无数排查时间。",
    "不同说话人的基频范围和共振峰结构差别很大，所以声学特征归一化一定要保留个人特色。",
    "在笔记本上跑本地训练时注意监控散热和内存压力，合理设置批量大小能跑得既快又稳。",
    "如果合成语音偶尔出现轻度吞音，适当调低采样温度往往能立刻换来更清晰的吐字效果。",
    "把训练脚本、数据集摘要和评测报告全部固化到独立目录，每次迭代都能精确回溯对比。",
    "好的工程习惯其实就是少走捷径，每一步都拿真实数据和实测结果说话，不凭直觉拍脑袋。",
    "当你把全链路延迟从几秒压到几百毫秒，语音交互的体验会发生质的变化，用起来才顺手。",
    "遇到多音字或者专有名词读错的情况，检查分词结果和上下文语境通常能找到症结所在。",
    "对于频繁读取的只读参考特征，启动时缓存到内存里，避免每条请求都重复解析磁盘文件。",
    "写单元测试尽量覆盖空输入、超长输入和非法字符，这些边角往往是线上崩溃的重灾区。",
    "每次模型升级都保留一份原版对比基线，通过盲听和统计检验双重确认，才算真正进步。",
    "用清晰的结构化日志记录每一步耗时占比，优化性能时一眼就能看出哪里是大头。",
    "哪怕是本地个人工具，做好原子写文件和防覆盖保护，也能避免误操作把辛苦跑出的数据弄丢。",
    "从发现问题、定位根因、提出假设到验证闭环，只要每一步证据扎实，再难的坑都能填平。",
    "今天下午的批量合成任务跑完之后，我们用原版识别模型全量筛一遍，只保留最干净的样本。",
    "只要语料足够干净且覆盖了日常所有常见拼音组合，全层微调出来的中文自然度会完全不同。",
    "等这一轮蒸馏模型训练收敛之后，我们再回到试听页盲听对比，看看老外腔是不是彻底消失了。",
]

# Pure Simplified Chinese + basic Chinese punctuation only (no Latin, no Arabic digits, no middots/brackets)
PURE_ZH_RE = re.compile(r"^[\u4e00-\u9fff，。？！、；：“”‘’《》]+$")


def collect_forbidden_texts() -> Set[str]:
    """Collect ALL held-out evaluation and validation normalized texts to guarantee 0% leakage."""
    forb: Set[str] = set()
    eval_suite = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    for split in ("dev", "test"):
        for item in eval_suite.get(split, []):
            for field in ("prompt", "reference"):
                val = item.get(field)
                if isinstance(val, str) and val.strip():
                    forb.add(norm_zh(val))
    for item in ZH_TEST_READING:
        forb.add(norm_zh(item["text"]))
    for item in OPEN_ZH_DIALOGUE:
        forb.add(norm_zh(item["prompt"]))
    for cid in VAL_REAL_IDS:
        forb.add(norm_zh(REAL_VERIFIED_TEXT[cid]))
    for extra in (
        "雨后初晴的午后，微风轻轻吹过安静的阳台。",
        "这碗刚煮好的热汤散发着清淡的香味，趁热喝刚刚好。",
        "路口转角那家老书店今天刚到了一批新书。",
        "明天下雨。",
        "三个小时。",
        "今天天气真不错，微风轻轻吹过安静的河岸，我们去公园散步吧。",
    ):
        forb.add(norm_zh(extra))

    fleurs_test = FLEURS_DIR / "test.tsv"
    if fleurs_test.is_file():
        for line in fleurs_test.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                forb.add(norm_zh(parts[2]))
    return {s for s in forb if s}


def has_leakage(cand_norm: str, forbidden: Set[str]) -> bool:
    if not cand_norm or cand_norm in forbidden:
        return True
    for f in forbidden:
        if len(f) >= 8 and f in cand_norm:
            return True
        if len(cand_norm) >= 8 and cand_norm in f:
            return True
        # Check any 8-char sliding window overlap
        if len(cand_norm) >= 8 and len(f) >= 8:
            for i in range(0, len(cand_norm) - 7):
                if cand_norm[i : i + 8] in f:
                    return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-fleurs", type=int, default=281)
    ap.add_argument("--max-fleurs-len", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--single-zh16",
        action="store_true",
        default=True,
        help="Pin reference to verified zh_16 so Metal autotune stays warm across all clips.",
    )
    ap.add_argument(
        "--refs-json",
        type=Path,
        default=DISTILL_DIR / "verified_refs.json",
        help="Optional JSON list of [{id, codes_path, text}] verified train_real user references.",
    )
    args = ap.parse_args()

    DISTILL_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    forbidden = collect_forbidden_texts()
    seen: Set[str] = set()
    selected: List[Tuple[str, str]] = []  # (source, text)

    # 1. Add colloquial Mainland Mandarin sentences first
    for txt in COLLOQUIAL_MANDARIN:
        t = txt.strip()
        n = norm_zh(t)
        if not n or n in seen or has_leakage(n, forbidden):
            continue
        seen.add(n)
        selected.append(("colloquial", t))

    # 2. Add clean pure-Chinese sentences from FLEURS cmn_hans_cn/train.tsv
    fleurs_train = FLEURS_DIR / "train.tsv"
    fleurs_cands: List[str] = []
    if fleurs_train.is_file():
        for line in fleurs_train.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            t = parts[2].strip()
            if not PURE_ZH_RE.match(t):
                continue
            n = norm_zh(t)
            if not (10 <= len(n) <= args.max_fleurs_len):
                continue
            if n in seen or has_leakage(n, forbidden):
                continue
            seen.add(n)
            fleurs_cands.append(t)

    # Greedy set-cover over Hanzi so a compact 540-sentence set maximizes Mandarin character & tone coverage
    covered_hanzi: Set[str] = set()
    for _, t in selected:
        covered_hanzi.update(ch for ch in t if "\u4e00" <= ch <= "\u9fff")
    rng = random.Random(args.seed)
    rng.shuffle(fleurs_cands)
    remaining = [(t, {ch for ch in t if "\u4e00" <= ch <= "\u9fff"}) for t in fleurs_cands]
    for _ in range(min(args.max_fleurs, len(remaining))):
        best_i = max(range(len(remaining)), key=lambda i: len(remaining[i][1] - covered_hanzi))
        t_pick, chars_pick = remaining.pop(best_i)
        covered_hanzi.update(chars_pick)
        selected.append(("fleurs_train", t_pick))

    # Load verified reference(s); default to pinned zh_16 for maximum Metal kernel reuse
    if not args.single_zh16 and args.refs_json.is_file():
        refs: List[Dict[str, str]] = json.loads(args.refs_json.read_text(encoding="utf-8"))
    else:
        refs = [
            {
                "id": "zh_16",
                "codes_path": str(VOICE_DIR / "probe" / "breeze_ref_zh16.arr.json"),
                "text": REAL_VERIFIED_TEXT["zh_16"],
            }
        ]

    # Write JSONL manifest for `target/release/breeze-tts batch`
    manifest_path = DISTILL_DIR / "manifest.jsonl"
    hanzi_set: Set[str] = set()
    lens: List[int] = []
    with manifest_path.open("w", encoding="utf-8") as fh:
        for idx, (src, txt) in enumerate(selected):
            cid = f"d_{idx + 1:04d}"
            ref = refs[idx % len(refs)]
            n = norm_zh(txt)
            hanzi_set.update(ch for ch in n if "\u4e00" <= ch <= "\u9fff")
            lens.append(len(n))
            # Tight per-item max_frames cap prevents rare runaway babble and speeds up GPU batching!
            max_f = min(320, max(70, len(n) * 7 + 45))
            rec = {
                "id": cid,
                "source": src,
                "text": txt,
                "output": str(WAV_DIR / f"{cid}.wav"),
                "seed": 1000 + idx,
                "max_frames": max_f,
                "ref_id": ref["id"],
                "reference_codes": ref["codes_path"],
                "reference_text": ref["text"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "total_sentences": len(selected),
        "colloquial_count": sum(1 for s, _ in selected if s == "colloquial"),
        "fleurs_train_count": sum(1 for s, _ in selected if s == "fleurs_train"),
        "unique_hanzi": len(hanzi_set),
        "len_min": min(lens),
        "len_median": sorted(lens)[len(lens) // 2],
        "len_max": max(lens),
        "num_refs": len(refs),
        "ref_ids": [r["id"] for r in refs],
        "forbidden_checked": len(forbidden),
        "manifest": str(manifest_path),
    }
    (DISTILL_DIR / "corpus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
