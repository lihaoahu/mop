"""Figure S1 (online supplement): English word clouds of the citation lexicon.

Same citation corpus and same segmentation as ``lexicon.py``, but every term
is mapped onto a controlled English label so that the clouds can be read
against the dimension definitions of the extractor prompt.  Terms that are
entity names, brands, units or non-specific fillers are already gone; here the
remaining Chinese terms are translated and synonyms are merged, so that a
cloud is a frequency profile over a shared English vocabulary.

Run from the project root:
    python experiments/figures/wordclouds.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from wordcloud import WordCloud  # noqa: E402

from lexicon import DIMS, SHADES, SEED, counts, load  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = HERE.parents[0] / "results"
FONT = fm.findfont(fm.FontProperties(family="DejaVu Sans"))

# ------------------------------------------------------------- translations
#: one English label per Chinese term; synonyms share a label so their counts
#: add up.  Terms not listed are dropped as noise for this figure.
EN = {
    # ---- shared
    "成本": "cost", "油耗": "fuel consumption", "高速": "highway",
    "电池": "battery", "保养": "maintenance", "百公里": "per 100 km",
    "发动机": "engine", "电费": "electricity cost", "充电": "charging",
    "价格": "price", "保值率": "resale value", "动力": "power",
    "通勤": "commuting", "用车成本": "cost of ownership",
    "使用成本": "running cost", "变速箱": "transmission", "维修": "repair",
    "经济性": "economy", "长途": "long distance", "效率": "efficiency",
    "结构": "structure", "复杂": "complexity", "简单": "simplicity",
    "稳定": "stability", "可靠性": "reliability", "可靠": "reliability",
    "故障率": "failure rate", "故障": "failures", "成熟": "maturity",
    "衰减": "degradation", "维护": "upkeep", "寿命": "service life",
    "使用寿命": "service life", "耐用": "durability", "安全": "safety",
    "风险": "risk", "更换": "replacement", "异响": "rattles",
    "低温": "low temperature", "质保": "warranty", "底盘": "chassis",
    "自燃": "fires", "磷酸": "LFP", "零下": "sub-zero", "失速": "stall",
    "老化": "aging", "品控": "quality control", "循环": "cycles",
    "离合器": "clutch", "机械": "mechanical", "三电": "electric drivetrain",
    "结构性": "structure", "复杂性": "complexity", "结构复杂": "complexity",
    "维修保养": "maintenance", "长期": "long term", "电机": "motor",
    # ---- cost
    "亏电油耗": "low-charge fuel use", "馈电油耗": "low-charge fuel use",
    "亏电": "low charge", "同级": "same segment", "省油": "fuel-saving",
    "便宜": "cheaper", "售价": "list price", "指导价": "list price",
    "油费": "fuel cost", "油价": "fuel price", "省钱": "savings",
    "能耗": "energy use", "用电": "electricity use", "市区": "city driving",
    "日常": "daily use", "购车": "purchase", "工况": "test cycle",
    "驱动": "drivetrain", "直驱": "direct drive", "WLTC": "WLTC",
    "残值": "residual value", "性价比": "value for money", "CLTC": "CLTC",
    "损耗": "energy loss", "万公里": "per 10,000 km",
    # ---- range
    "续航": "range", "续航里程": "range", "长续航": "long range",
    "纯电续航": "electric range", "纯电续航里程": "electric range",
    "续航焦虑": "range anxiety", "里程焦虑": "range anxiety",
    "焦虑": "anxiety", "出行": "trips", "充电桩": "chargers",
    "加油": "refueling", "冬天": "winter", "冬季": "winter",
    "满电": "full charge", "满油": "full tank", "加满": "fill up",
    "电池容量": "battery capacity", "电池电量": "state of charge",
    "里程": "mileage", "油箱": "fuel tank", "用油": "petrol use",
    "补能": "energy replenishment", "短板": "shortcoming",
    "痛点": "pain point", "低温": "low temperature", "短途": "short trips",
    "英里": "miles", "空调": "air conditioning", "腰斩": "halved",
    "规划": "planning", "一箱": "one tank", "担心": "worry",
    "顾虑": "concern", "需求": "need", "排队": "queuing",
    "加油站": "fuel stations", "限制": "limitation", "标称": "rated",
    "城市": "city", "方便": "convenience", "油耗": "fuel consumption",
    # ---- refueling
    "快充": "fast charging", "超充": "supercharging", "闪充": "flash charging",
    "服务区": "service areas", "基础设施": "infrastructure",
    "设施": "facilities", "便利性": "convenience", "充电时间": "charging time",
    "充电站": "charging stations", "缓解": "relief", "队伍": "queues",
    "速度": "speed", "依赖": "reliance", "普及": "adoption",
    "分钟": "minutes", "几分钟": "minutes", "五分钟": "five minutes",
    "半小时": "half an hour", "节假日": "holidays", "网络": "network",
    "家里": "home", "高压": "high voltage", "路线": "route",
    "覆盖": "coverage", "电量": "charge level", "充满": "full charge",
    "偏远地区": "remote areas", "公共": "public", "安装": "installation",
    "等待": "waiting", "兜底": "fallback", "补充": "top-up",
    "车主": "owners", "省心": "peace of mind",
    # ---- policy
    "绿牌": "green plate", "蓝牌": "blue plate", "牌照": "license plate",
    "车牌": "license plate", "购置税": "purchase tax", "政策": "policy",
    "限行": "traffic restriction", "补贴": "subsidy",
    "优惠": "incentives", "政策优惠": "policy incentives",
    "激励": "incentives", "限牌": "plate quota", "摇号": "plate lottery",
    "减免": "tax relief", "免税": "tax exemption", "免征": "tax exemption",
    "车船税": "vehicle and vessel tax", "税收": "taxation",
    "福利": "benefits", "红利": "benefits", "免费": "free",
    "减半": "halved", "节能": "energy saving", "政府": "government",
    "国家": "national", "地方": "local", "限号": "odd-even restriction",
    "限购": "purchase restriction", "大城市": "big cities",
    "一线": "tier-1 cities", "北京": "Beijing", "上海": "Shanghai",
    "特权": "privileges", "路权": "road access", "环保": "environmental",
    "排放": "emissions", "优先": "priority", "门槛": "threshold",
    "权益": "rights", "资格": "eligibility", "停车": "parking",
    # ---- driving
    "平顺": "smoothness", "加速": "acceleration", "噪音": "noise",
    "安静": "quietness", "静音": "quietness", "驾驶": "driving", "顿挫": "jerkiness",
    "驾驶体验": "driving experience", "响应": "response",
    "性能": "performance", "换挡": "gear shift", "静谧性": "quietness",
    "静谧": "quietness", "起步": "launch", "质感": "build quality",
    "扭矩": "torque", "输出": "output", "零百": "0-100 km/h",
    "百公里加速": "0-100 km/h", "提速": "pick-up", "操控": "handling",
    "内燃机": "combustion engine", "低速": "low speed",
    "舒服": "comfortable", "舒适": "comfort", "乐趣": "driving fun",
    "超车": "overtaking", "电驱": "electric drive", "声浪": "engine note",
    "四驱": "all-wheel drive", "震动": "vibration", "转速": "rpm",
    "悬架": "suspension", "马力": "horsepower", "油门": "throttle",
    "调校": "tuning", "迟滞": "lag", "分贝": "decibels",
    "驾乘": "ride quality", "启动": "start-up", "模式": "drive mode",
    # ---- other
    "销量": "sales", "空间": "interior space", "配置": "features",
    "智能": "smart features", "智能化": "intelligence",
    "同比": "year on year", "增速": "growth", "功能": "functions",
    "设计": "design", "辅助驾驶": "assisted driving",
    "零排放": "zero emissions", "轴距": "wheelbase", "车身": "body",
    "版本": "versions", "后备箱": "trunk", "座舱": "cabin",
    "标配": "standard equipment", "车机": "infotainment",
    "尺寸": "dimensions", "科技": "technology", "二手车": "used cars",
    "后排": "rear seat", "锂电池": "lithium battery",
    "容积": "volume", "激光雷达": "LiDAR", "前脸": "front fascia",
    "热效率": "thermal efficiency", "座椅": "seats",
    "腿部": "legroom", "高端": "premium", "造型": "styling",
    "放电": "discharging", "过渡": "transition", "芯片": "chips",
    "尾气": "exhaust", "研发": "R&D", "能源": "energy",
    "架构": "architecture", "电池组": "battery pack",
    "加热": "heating", "续航": "range", "驾驶": "driving",
    "辅助": "assisted", "长途": "long distance", "高速": "highway",
    "成本": "cost", "效率": "efficiency", "城市": "city",
    "结构": "structure", "复杂": "complexity",
}

#: terms that are informative in one dimension and noise in another
DROP = {
    "cost": {"结构", "复杂", "动力", "驱动", "电耗"},
    "reliability": {"绿牌", "成本", "保值率", "充电", "高速", "底盘", "万公里"},
    "policy": {"成本", "省心", "稳定"},
    "other": {"结构", "复杂", "动力"},
    "range": {"加油", "充电桩"},
    "refueling_convenience": {"电池", "续航", "技术", "动力"},
}


def english_counts(raw, dim):
    out = Counter()
    drop = DROP.get(dim, set())
    for term, n in raw.items():
        if term in drop:
            continue
        lab = EN.get(term)
        if lab:
            out[lab] += n
    return out


# ------------------------------------------------------------------ drawing

#: panel geometry (inches) inside a 6.0 x 5.02 in figure
FIG_W, FIG_H = 6.0, 5.02
MARGIN_L, MARGIN_T, MARGIN_B = 0.03, 0.19, 0.03
COL_GAP, ROW_GAP = 0.10, 0.25
PANEL_W = (FIG_W - 2 * MARGIN_L - COL_GAP) / 2
PANEL_H = (FIG_H - MARGIN_T - MARGIN_B - 3 * ROW_GAP) / 4

#: (dimension, row, col, colspan)
LAYOUT = [
    ("cost", 0, 0, 1),
    ("driving_experience", 0, 1, 1),
    ("range", 1, 0, 1),
    ("refueling_convenience", 1, 1, 1),
    ("reliability", 2, 0, 1),
    ("policy", 2, 1, 1),
    ("other", 3, 0, 2),
]
TITLE = {
    "cost": "Cost", "driving_experience": "Driving Experience", "range": "Range",
    "refueling_convenience": "Refueling Convenience",
    "reliability": "Reliability", "policy": "Policy", "other": "Other",
}
NMAX = {"other": 20}
DEFAULT_NMAX = 17
GAMMA = 0.6


def cloud(freq, dim, width_px, height_px, nmax):
    shades = SHADES[dim]

    def color_func(word, font_size, position, orientation, random_state=None, **kw):
        return shades[sum(ord(c) for c in word) % 2]

    freq = {w: c ** GAMMA for w, c in freq.items()}
    wc = WordCloud(
        font_path=FONT,
        width=width_px,
        height=height_px,
        background_color="white",
        max_words=nmax,
        prefer_horizontal=1.0,
        max_font_size=int(height_px * 0.21),
        min_font_size=int(height_px * 0.070),
        margin=int(height_px * 0.09),
        collocations=False,
        random_state=SEED + DIMS.index(dim),
        color_func=color_func,
        scale=2,
    )
    return wc.generate_from_frequencies(freq)


def main():
    by_dim = load()
    raw = {d: counts(by_dim[d]) for d in DIMS}

    audit = {}
    for d in DIMS:
        ec = english_counts(raw[d], d)
        audit[d] = {
            "n_citations": len(by_dim[d]),
            "n_terms": len(ec),
            "top_terms": [{"term": w, "count": n} for w, n in ec.most_common(60)],
        }
        # terms among the 45 most frequent that the dictionary drops: should all
        # be entity names, brands or fillers, never a criterion word
        unmapped = [w for w, _ in raw[d].most_common(45) if EN.get(w) is None]
        print(f"== {d} ({len(by_dim[d])}) top: "
              + ", ".join(f"{w}:{n}" for w, n in ec.most_common(14)))
        print("   dropped from top-45:", " ".join(unmapped))
    with open(RESULTS / "wordclouds.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    fig.patch.set_facecolor("white")

    for dim, row, col, span in LAYOUT:
        w = PANEL_W * span + COL_GAP * (span - 1)
        x = MARGIN_L + col * (PANEL_W + COL_GAP)
        y_top = MARGIN_T + row * (PANEL_H + ROW_GAP)
        y = FIG_H - y_top - PANEL_H

        ax = fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, PANEL_H / FIG_H])
        ec = english_counts(raw[dim], dim)
        scale_px = 560
        cap = NMAX.get(dim, DEFAULT_NMAX)
        ranked = ec.most_common()
        img = None
        for k in range(cap, 7, -1):
            freq = dict(ranked[:k])
            trial = cloud(freq, dim,
                          int(w * scale_px), int(PANEL_H * scale_px), k)
            if len(trial.layout_) == k:
                img = trial
                break
        if img is None:
            raise RuntimeError(f"no word count fits for {dim}")
        ax.imshow(img.to_array(), interpolation="bilinear")
        ax.set_axis_off()
        ax.set_title(f"{TITLE[dim]}  (n = {len(by_dim[dim]):,})",
                     loc="left", fontsize=8.2, fontweight="bold",
                     color=SHADES[dim][0], pad=3.5)
        print(f"    {dim}: {len(img.layout_)} words placed (cap {cap})")

    fig.savefig(OUT / "dimension_lexicon.pdf", facecolor="white")
    fig.savefig(OUT / "dimension_lexicon.png", facecolor="white", dpi=300)
    plt.close(fig)
    print("written:", OUT)


if __name__ == "__main__":
    main()