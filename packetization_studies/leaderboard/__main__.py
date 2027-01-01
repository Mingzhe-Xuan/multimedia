"""Render development results. The manually audited status outside the markers is preserved."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .activation import extend
from .activity import AREA_FILE, high_activity
from .schedules import schedules
from .policies import decisions
from .data import CHANNELS, NAMES, branches, breadth, check, panels, primary, read

BEGIN = "<!-- BEGIN paired-development-v1 -->"
END = "<!-- END paired-development-v1 -->"
QUOTA = "idea_901"


def table(headings, rows, text=2):
    def line(fields):
        return "| " + " | ".join(map(str, fields)) + " |"

    check(all(len(row) == len(headings) for row in rows), "column mismatch")
    return "\n".join([line(headings), line(["---"]*text + ["---:"]*(len(headings)-text)),
                      *(line(row) for row in rows)])


def ranking(counts):
    """Equal denominators within each table. Rank before rounding."""
    wins = sorted(counts, key=lambda k: (-counts[k], k))
    for key in wins:
        yield 1 + sum(v > counts[key] for v in counts.values()), key


def label(name):
    if name == QUOTA:
        return "**901 固定分支配额**"
    return name


def quality(mse):
    psnr = -10 * np.log10(mse)
    return [f"{1000*mse.mean():.4f}", f"{psnr.mean():.3f}",
            f"{np.quantile(psnr, .05):.3f}", f"{psnr.var():.3f}"]


def overview(a, video):
    methods = a["methods"].tolist()
    n = a["clean_mse"].size
    scores = dict(zip(methods, a["passed"].sum((1, 2, 3, 4)).tolist()))
    top = max(scores.values())
    winners = a["passed"].sum((1, 3, 4)).max(0)
    quality_rows, costs, breakdown = [], [], []
    for rank, name in ranking(scores):
        i = methods.index(name)
        mark = [rank, label(name)]
        hits = scores[name]
        quality_rows.append([*mark, hits, f"**{100*hits/n:.3f}**", f"{100*(hits-top)/n:+.3f}",
                             *quality(a["mse"][i]), f"{a['ssim'][i].mean():.5f}"])
        budget = [*mark, f"{a['bpp'][i].mean():.6f}", f"{a['selector_bytes'][i].mean():.2f}",
                  f"{a['selection_ms'][i].mean():.3f}", f"{a['receive_ms'][i].mean():.3f}", 0]
        if not video:
            budget.append(f"{1000*a['crop_mse'][i].mean():.4f}")
        costs.append(budget)
        cells = []
        for hit, high in zip(a["passed"][i].sum((0, 2, 3)), winners):
            pct = f"{hit*100*len(CHANNELS)/n:.2f}"
            cells.append(f"**{pct}**" if hit == high else pct)
        breakdown.append([*mark, *cells])
    keys = ["名次", "方法"]
    costs_head = [*keys, "估计 bpp", "选择 B", "发送 ms", "接收 ms", "解码失败"]
    if not video:
        costs_head.append("裁切 MSE ×10³")
    return "\n\n".join([
        table([*keys, "达标数", "达标率 % ↑", "距首位 pp", "MSE ×10³ ↓", "PSNR ↑", "P05 ↑",
               "方差 ↓", "SSIM ↑"], quality_rows),
        "#### 各信道达标率（%）", "按总榜排序，粗体为所在列最高值，含并列。",
        table([*keys, *CHANNELS], breakdown),
        "#### 码率、信令和布局耗时", table(costs_head, costs)
    ])


def tag(name):
    if name == QUOTA:
        return "固定配额"
    if name in NAMES:
        return "公共"
    if name.startswith("016/"):
        return "016 预登记" if name == "016/main" else "016 对照"
    if name.startswith("006/"):
        return "006 预登记" if name == "006/prefix·C1" else "006 对照"
    if name.startswith("009/"):
        return "009 预登记" if name == "009/adaptive" else "009 对照"
    if name.startswith("027/"):
        return "027 预登记" if name == "027/area" else "027 对照"
    if name.startswith("024/"):
        if name == "024/joint·C0":
            return "024 预登记"
        if name == "024/joint·C1":
            return "024 镜像消融"
        return "024 固定" if set(name[4:-3]) <= {"D", "C"} else "024 对照"
    if name.startswith("020/"):
        return "020 固定" if len(name) == 9 else "020 对照"
    return "固定布局"


def detail(channel, clean, arms, ssim=None):
    counts = {k: int((v <= 2*clean).sum()) for k, v in arms.items()}
    best = max(counts.values())
    n = clean.size
    rows = []
    for rank, name in ranking(counts):
        hits, arr = counts[name], arms[name]
        label_text = label(name)
        if tag(name).endswith("预登记"):
            label_text = f"**{label_text}**"
        rows.append([rank, label_text, tag(name), hits, f"{100*hits/n:.3f}",
                     f"{100*(hits-best)/n:+.3f}", *quality(arr)])
    head = ["名次", "方法", "来源", "达标数", "达标率 %", "距首位 pp", "MSE ×10³", "PSNR", "P05", "方差"]
    if ssim is not None:
        check(ssim.keys() <= arms.keys() and all(x.shape == clean.shape and
              np.isfinite(x).all() for x in ssim.values()), "scope of SSIM")
        head.append("SSIM")
        for row, (_, name) in zip(rows, ranking(counts)):
            row.append(f"{ssim[name].mean():.5f}" if name in ssim else "—")
    return "\n\n".join([f"### {channel} · {len(rows)} 项", table(head, rows, text=3)])


def section(root):
    v, im = primary(root)
    results = {c: (x, y) for c, x, y in panels(root, v)}
    for c, (clean, arms) in results.items():
        ssim = {k: v["ssim"][i, :, CHANNELS.index(c)] for i, k in enumerate(v["methods"])}
        if c == "iid30":
            trees = schedules(root, v, clean, arms, ssim)
            extend(root, v, clean, arms, ssim)
            decisions(root, trees, clean, arms, ssim)
        results[c] = (clean, arms, ssim)
    high = high_activity(v, results["iid30"], read(root, AREA_FILE), read(root, "decision-706/controls.npz"))
    b1 = read(root, "branches-696/controls.npz")
    results["iid20"] = branches(v, b1)
    subset = breadth(v, read(root, "breadth-659/controls.npz"), results["EP6"][1])
    ablation = []
    for k in ("main", "ungated", "u_gate"):
        i = b1["methods"].tolist().index(k)
        ablation.append([k, int(b1["passed"][i].sum()), *quality(b1["mse"][i]),
                         f"{b1['ssim'][i].mean():.5f}"])
    return "\n\n".join([
        BEGIN,
        "## GRACE 开发集 · 九信道总榜",
        "25 个源视频，每种信道 3 条轨迹，每条 15 个 P 帧，**每项 10,125 帧**。"
        "GRACE 2048，10 个逻辑包，另有独立刷新事件。"
        "[14 项公共基线](experiments/p3-grace.md)与[本项目 901 固定分支配额](experiments/quota.md)同场比较。"
        "901 是针对性基线，不计作新策略达标。两项领先布局只相差 1 帧。",
        overview(v, True),
        "## ResiComp 开发集 · Kodak",
        "[16 张图像](experiments/p3-kodak.md)，9 个信道，各重复 3 次，**每项 432 次**。"
        "IntraSlice，λ = 0.0017，每图 10 个逻辑包。主表为填充域。"
        "图像用于快速诊断，不计入视频验收。",
        overview(im, False),
        "## GRACE 开发集 · 单信道扩展对照",
        "每项 1,125 帧，含公共基线、901 及有该信道完整配对回放的研究布局和选择器。"
        "各方法使用相同的 25 源与三重复。窗首动作在三重复上共享，逐帧决策沿各自真实前缀回放。"
        "学习选择器按源留出，不允许事后择优。主要研究选择器另标预登记。"
        "排名表示本次开发样本的观测值，不能代替验证集或终验。",
        "固定布局对应 [002](experiments/idea_002.md)、[009](experiments/idea_009.md)和"
        "[010](experiments/idea_010.md)，另列 [017 三个固定相位](experiments/idea_017.md)。"
        "[006](experiments/idea_006.md) 的 C0、C1 是集中方向，"
        "两方向分别计分。009 的 N/M 为交替两端，R/L 为固定一侧。"
        "只保留可用发送端信息的对照，不含特权特征、镜像平均、人工擦除或 Oracle。"
        "以逐帧 MSE 复算 PSNR、P05 与方差。SSIM 仅在全体样本均有同口径记录时列出，缺项记为 —。",
        "[020 六条完整序列](experiments/idea_020.md)用 A 表示 4/4/1、B 表示 5/2/2。"
        "J 前缀代表仅在启用窗内替换，direct3 与 direct8 按达标率预测选三项或八项，"
        "mse8、ratio8、normal8 分别按原始失真、归一化失真和正态近似选择。"
        "020 的主判向器已在必要条件处止损，未列作实测方法。",
        "[024](proposals/idea_024.md) 的五位日程按发送顺序列出，D 为元素随机，C 为能量集中。"
        "纯 D、纯 C 已在端点行计入。每条日程均从同一干净窗首沿自身接收参考运行。"
        "新测的端点先逐帧核对 MSE，再用于补齐同一路径的 SSIM。",
        "024 的 joint 使用前一帧两种分包都达标时的交互。nohistory 只用当前量化特征和窗内位置，"
        "direct 用完整动作前缀，noJ 去掉最近一步交互，backward 按后续预测动作递推。"
        "每项均按源留出。joint·C1 仅供镜像复核，未作为该提案的对手。",
        detail("iid20", *results["iid20"]),
        "[016 额外消融](experiments/idea_016.md)仅考察去掉准入和改用原 U，单列复核。"
        "主法与去准入动作全同，U 替换改变了部分像素，达标总数不变。",
        table(["消融", "达标数", "MSE ×10³", "PSNR", "P05", "方差", "SSIM"], ablation, text=1),
        *(detail(channel, *results[channel]) for channel in ("iid30", "EP6", "iid10")),
        "## GRACE 开发集 · 027 高时间活动组",
        "[027](proposals/idea_027.md) 按源视频时间活动排序，选定高组 13 源。每项 585 帧。"
        "以下 9 个新布局与 161 个已有布局使用同一组视频、轨迹与干净参考。旧方法直接抽取原留出结果，未在高组重拟合。"
        "area 为主法，endpoint、energy、gradient 分别衡量位移、能量和一阶差分。"
        "zero 为零旋转，plus1、plus2 对主法做全局重标，const1、const2 固定重标。仅计真实轨迹。",
        detail("IID30 · 高时间活动组", *high),
        "## GRACE 开发集 · 005 校准外子集",
        "[005](experiments/idea_005.md)只在去掉五个制表源后运行六个固定对照。"
        "下表统一为其余 20 源，每项 900 帧。其余方法从同一 EP6 面板抽取对应源的留出结果，"
        "未重拟合。该回顾表不用于重设验收场景。",
        detail("EP6 · 去掉五个制表源", *subset, {k: x[5:] for k, x in results["EP6"][2].items()}),
        END,
    ])


def update(doc, block):
    check(doc.count(BEGIN) == doc.count(END) == 1 and doc.index(BEGIN) < doc.index(END),
          "missing or repeated markers")
    return doc[:doc.index(BEGIN)] + block + doc[doc.index(END)+len(END):]


def main():
    cli = ArgumentParser()
    cli.add_argument("--reports", type=Path, default=Path(".packetlab/reports"))
    cli.add_argument("--check", action="store_true", help="fail on stale documentation")
    args = cli.parse_args()
    path = Path("docs/research/packetization/leaderboard.md")
    current = path.read_text(encoding="utf8")
    new = update(current, section(args.reports))
    if args.check:
        check(new == current, "stale leaderboard")
    elif new != current:
        path.write_text(new, encoding="utf8")
    print("v1 development tables verified", path)


if __name__ == "__main__":
    main()
