"""Citation lexicon of the seven evaluation dimensions (segmentation stage).

For every judgment the extractor returns a dimension label and a verbatim
citation.  The citations are grouped by dimension and segmented with jieba;
the shared entity vocabulary (energy-type names, brands, units) and discourse
fillers are removed so that what remains is the lexicon of the criterion each
dimension evaluates.

Reads only the released corpus ``experiments/case_study/energy_pairs.jsonl``:
the corpus already replicates the generic new-energy split, so each row is one
judgment and no multiplicity is applied here.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))

import jieba  # noqa: E402

from common.paths import DIMS, ENERGY_PAIRS  # noqa: E402

SEED = 20261216

# ---------------------------------------------------------------- vocabulary

#: domain compounds jieba would otherwise split (增程式 -> 增程 + 式)
CUSTOM = [
    "增程式", "增程车", "增程器", "插电式混动", "插电混动", "插混车", "插混",
    "油电混动", "油混", "混动车", "混动", "纯电动", "纯电动车", "电动车", "纯电车",
    "纯电版", "纯电", "电车", "燃油车", "油车", "燃油", "新能源", "新能源车",
    "长续航", "续航里程", "纯电续航", "续航焦虑", "里程焦虑", "续航",
    "充电桩", "快充", "慢充", "直流快充", "充电时间", "充电", "补能", "加油", "加油站",
    "保值率", "购置税", "用车成本", "使用成本", "电费", "油费", "保养", "维修", "质保",
    "亏电油耗", "馈电油耗", "百公里", "公里", "万元", "售价", "价格", "成本",
    "驾驶体验", "驾驶", "体验", "操控", "底盘", "悬架", "转向", "刹车", "油门",
    "变速箱", "换挡", "顿挫", "平顺", "加速", "百公里加速", "零百", "动力", "扭矩",
    "发动机", "电机", "电控", "电池", "电池包", "三电", "能量密度",
    "噪音", "风噪", "胎噪", "静谧性", "静谧", "隔音", "NVH", "舒适", "座椅",
    "空间", "后备箱", "内饰", "做工", "配置", "车机", "智能驾驶", "辅助驾驶", "智能化",
    "故障率", "可靠性", "可靠", "稳定", "成熟", "衰减", "寿命", "故障", "耐久",
    "绿牌", "蓝牌", "牌照", "限行", "限牌", "路权", "补贴", "免征", "减免", "免税",
    "新能源指标", "摇号", "政策", "基础设施", "服务区", "排队", "长途", "通勤",
    "高速", "市区", "城市", "冬天", "低温", "亏电", "满电", "纯电续航里程",
]

for w in CUSTOM:
    jieba.add_word(w)

#: function words, discourse fillers, non-specific evaluatives
STOP_FUNCTION = set("""
没有 可能 可以 直接 如果 不用 相比 需要 就是 很多 因为 一些 以上 一个 明显 不是 左右
普遍 起来 现在 时间 接近 完全 甚至 不少 不如 还是 这个 达到 实现 为了 几乎 大部分
确实 这种 依然 只有 不到 一样 已经 使用 相对 表现 问题 情况 方面 什么 怎么 这样
那样 但是 而且 或者 以及 所以 虽然 不过 其实 感觉 觉得 差不多 比较 非常 特别 真的
更多 更好 不错 优势 缺点 不足 更加 一点 时候 然后 大家 我们 他们 之所以 无论 不管
对于 关于 由于 通过 进行 具有 存在 出现 认为 表示 来说 的话 的确 当然 毕竟 只能 才能
还有 多少 几个 一种 那个 这些 那些 这里 那里 另外 此外 同时 并且 其他 反而 而是 只是
仅仅 唯独 一般 通常 主要 重要 关键 基本 绝对 十分 相当 稍微 略微 有点 有些 一部分
解决 提供 采用 增加 降低 提高 减少 超过 保持 保证 影响 决定 选择 用户 消费者 部分
不能 不会 能否 是否 而言 因此 从而 进而 例如 比如 包括 及其 及其 以上 以下 之间
技术 系统 享受 体验 感受 状态 传统 级别 市场 水平 方面
之后 之前 以来 当时 目前 当前 整体 总体 综合 整体上 本质上 实际上 事实上 意义上
方面 层面 角度 程度 水平 过程 方式 方法 方法上 形态 形式 类型 种类
""".split())

#: the energy types and the objects being compared: shared by every dimension
STOP_ENTITY = set("""
燃油 纯电 插混 增程 混动 油混 电动车 电车 增程车 插混车 混动车 燃油车 油车
纯电动 纯电动车 纯电版 增程式 增程器 插电混动 插电式混动 新能源 新能源汽车 新能源车
车型 汽车 车辆 新车 车辆上 车 电车 纯电车 电动汽车 油电混动 插电式混动
""".split())

#: brands, platforms and model lines
STOP_BRAND = set("""
比亚迪 丰田 本田 日产 大众 奥迪 宝马 奔驰 吉利 长城 奇瑞 长安 广汽 上汽 一汽 东风
特斯拉 理想 蔚来 小鹏 问界 深蓝 领克 极氪 零跑 哪吒 魏牌 哈弗 坦克 传祺 荣威 名爵
凯迪拉克 别克 雪佛兰 福特 马自达 现代 起亚 沃尔沃 雷克萨斯 保时捷 路虎 捷豹 三菱
大 众 本 田 丰 田
""".split())

#: measurement units left behind once digits are stripped
STOP_UNIT = set("""
公里 千米 万元 元 美金 美元 欧元 分钟 小时 秒 度 千瓦 功率 千瓦时 升 公里数
""".split())

LATIN_KEEP = {"CLTC", "NEDC", "WLTC"}

#: discourse particles, quantifiers and connective verbs seen in the clouds
STOP_DISCOURSE = set("""
那种 开着 带来 追求 一台 最大 全程 介入 切换 高于 低于 更高 对比 一半 一次 一年 三年
上要 未来 不再 不算 一张 那么 属于 获得 拿到 面临 不了 容易 相关 偏向 难求 往往
之前 之后 起来 下去 出来 过来 下来 上来 上去 进去 回去 一是 二是 其一 其二 首先
其次 最后 总之 其余 其中 当中 本身 自身 各自 互相 彼此 某些 某种 某个 任何 所有
每个 每年 每天 如今 当下 以后 以前 刚才 曾经 正在 将要 仍然 尚且 恐怕 大概 也许
或许 应该 必须 值得 允许 使得 导致 造成 引起 产生 形成 成为 作为 等于 包含 涉及
针对 依据 根据 按照 基于 鉴于 随着 尽管 即使 除非 一旦 再者 反之 否则 不然 与其
宁可 宁愿 专门 主要 明显 突出 显著 大量 小幅 大幅 略微 稍微 尤其 特别是 特别是
的话 来说 而言 上看 来看 可见 看来 似乎 好像 仿佛 简直 几乎 差不多 相当 颇为
只要 单独 背景 平台 普通 支持 固定 麻烦 无需 不便 继续 好处 实际 远超 英寸 国产
场景 同价位 所谓 多数 少数 个别 部分 全部 大多 许多 不少 少量 大量 整体上
意味着 经过 一套 更为 不仅 同样 健康 发展 省去 充放 两台 之后 比如 例如
""".split())

STOP = STOP_FUNCTION | STOP_ENTITY | STOP_BRAND | STOP_UNIT | STOP_DISCOURSE

# ------------------------------------------------------------------ reading


def load():
    """Citation text per dimension, from the released corpus (already split)."""
    by_dim = {d: [] for d in DIMS}
    with ENERGY_PAIRS.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            for q in rec.get("comparison_pairs", []):
                dim = q.get("dimension")
                if dim not in by_dim:
                    continue
                txt = " ".join(str(x) for x in (q.get("quotes") or []) if x).strip()
                if txt:
                    by_dim[dim].append(txt)
    return by_dim


def clean(text):
    text = re.sub(r"[0-9]+(?:\.[0-9]+)?", " ", text)
    text = re.sub(r"[^一-龥A-Za-z]", " ", text)
    return text


def tokenize(text):
    out = []
    for w in jieba.cut(clean(text)):
        w = w.strip()
        if len(w) < 2 or w in STOP or w.isdigit():
            if w.upper() in LATIN_KEEP:
                out.append(w.upper())
            continue
        if re.fullmatch(r"[A-Za-z]+", w):
            if w.upper() in LATIN_KEEP:
                out.append(w.upper())
            continue
        out.append(w)
    return out


def counts(cites):
    c = Counter()
    for s in cites:
        c.update(tokenize(s))
    return c


# ------------------------------------------------------------------ drawing

SHADES = {
    "cost": ["#7C2D12", "#B45309", "#D97706", "#F59E0B"],
    "driving_experience": ["#1E3A8A", "#1D4ED8", "#2563EB", "#3B82F6"],
    "range": ["#134E4A", "#0F766E", "#0D9488", "#14B8A6"],
    "refueling_convenience": ["#4C1D95", "#6D28D9", "#7C3AED", "#8B5CF6"],
    "reliability": ["#1E293B", "#334155", "#475569", "#64748B"],
    "policy": ["#7F1D1D", "#991B1B", "#B91C1C", "#DC2626"],
    "other": ["#374151", "#4B5563", "#6B7280", "#9CA3AF"],
}