"""Bước 7 - vẽ các hình kết quả từ ``reports/evidence.json``.

Script này không tính lại con số nào: mọi giá trị trên hình đều đọc từ tệp bằng chứng do bước 6 ghi ra, nên hình
và trang web luôn khớp nhau. Riêng hình vùng chú ý chạy mô hình ONNX trên vài ảnh mẫu của tập kiểm thử.

Quy ước trình bày: một màu cho một chuỗi, màu thứ hai chỉ khi có chuỗi thứ hai, thang một sắc cho đại lượng có
thứ tự, chữ luôn dùng màu mực (không tô theo màu dữ liệu), lưới mảnh và chìm.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator

from durian_leaf import config

INK, MUTED, GRID, AXIS, SOFT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BLUE, ORANGE = "#257de0", "#f47230"
ORDINAL = ["#84b9f3", "#257de0", "#0f4a96"]                       # nhẹ -> nặng, một sắc xanh
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
DPI = 170


def vn(value: float, digits: int = 3) -> str:
    """Số thập phân viết kiểu Việt Nam (dấu phẩy)."""
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}".replace(".", ",") + "%"


def number(value: int) -> str:
    """Số nguyên có dấu chấm ngăn hàng nghìn (1.276)."""
    return f"{int(value):,}".replace(",", ".")


def comma_axis(axis, digits: int = 2) -> None:
    axis.set_major_formatter(lambda value, _: vn(value, digits))


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "legend.fontsize": 9.5,
    })


def canvas(width: float, height: float, title: str, subtitle: str, left: float, right: float = 0.97,
           bottom: float = 0.6, top: float = 1.05, **grid):
    """Khung hình có tiêu đề (nêu kết luận) và phụ đề (nêu cách đọc); lề tính bằng inch."""
    fig, axes = plt.subplots(figsize=(width, height), **grid)
    fig.subplots_adjust(left=left, right=right, bottom=bottom / height, top=1 - top / height)
    fig.text(0.02, 1 - 0.22 / height, title, fontsize=13.5, fontweight="semibold", ha="left", va="top")
    fig.text(0.02, 1 - 0.56 / height, subtitle, fontsize=9.8, color=MUTED, ha="left", va="top")
    return fig, axes


def save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=DPI)
    plt.close(fig)
    print("   ", name)


# --- 1. So sánh các hướng mô hình --------------------------------------------------------------------------------

def figure_comparison(evidence: dict) -> None:
    backbone = evidence["model"]["backbone"]
    tracks = [("leaf6", "6 lớp trên ảnh lá chụp cận"), ("all15", "15 lớp, cả hai nguồn ảnh")]
    rows = {track: sorted((r for r in evidence["cv"] if r["track"] == track), key=lambda r: r["f1_mean"])
            for track, _ in tracks}
    best = max(evidence["cv"], key=lambda r: (r["track"] == "all15", r["f1_mean"]))
    counts = [max(len(rows[track]), 1) for track, _ in tracks]
    height = 1.75 + 0.42 * sum(counts) + 0.55
    fig, axes = canvas(
        10, height,
        f"Tinh chỉnh toàn mạng dẫn đầu: macro-F1 kiểm định chéo {vn(best['f1_mean'])} trên 15 lớp",
        "Chấm tròn là trung bình 5 fold, vạch ngang là ± 1 độ lệch chuẩn. Mô hình được chọn tô xanh.",
        left=0.47, right=0.86, bottom=0.55, top=1.2, nrows=2, sharex=True,
        gridspec_kw={"height_ratios": counts, "hspace": 0.38},
    )
    low = min(r["f1_mean"] - r["f1_std"] for r in evidence["cv"])
    for ax, (track, label) in zip(axes, tracks):
        for y, row in enumerate(rows[track]):
            chosen = row.get("key") == backbone
            colour = BLUE if chosen else SOFT
            ax.plot([row["f1_mean"] - row["f1_std"], row["f1_mean"] + row["f1_std"]], [y, y], color=colour, lw=2,
                    solid_capstyle="round", zorder=2)
            ax.scatter(row["f1_mean"], y, s=64, color=colour, edgecolor="white", linewidth=2, zorder=3)
            ax.text(row["f1_mean"] + row["f1_std"] + 0.004, y, f"{vn(row['f1_mean'])} ± {vn(row['f1_std'])}",
                    va="center", ha="left", fontsize=9.5, fontweight="semibold" if chosen else "normal")
        ax.set_yticks(range(len(rows[track])))
        ax.set_yticklabels([r["model"] for r in rows[track]], color=INK, fontsize=9.5)
        ax.set_ylim(-0.6, len(rows[track]) - 0.4)
        ax.set_title(label, loc="left", fontsize=10.5, color=MUTED, pad=6)
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlim(np.floor(low * 20) / 20 - 0.005, 1.0)
    comma_axis(axes[-1].xaxis)
    axes[-1].set_xlabel("macro-F1 (kiểm định chéo 5 fold trên phần phát triển)")
    save(fig, "so_sanh_mo_hinh.png")


# --- 2. F1 từng lớp trên tập kiểm thử ----------------------------------------------------------------------------

def figure_per_class(evidence: dict) -> None:
    test = evidence["test"]
    rows = sorted(test["per_class"], key=lambda r: r["f1"])
    worst = rows[0]
    fig, ax = canvas(
        9.4, 1.6 + 0.4 * len(rows),
        f"Tập kiểm thử: macro-F1 {vn(test['f1_macro'])}, lớp khó nhất là {worst['name_vi']} ({vn(worst['f1'], 2)})",
        f"F1 của từng lớp trên {test['n']} ảnh mô hình chưa từng thấy. Số trong ngoặc là số ảnh kiểm thử của lớp.",
        left=0.36, right=0.9, bottom=0.6, top=1.0,
    )
    low = min(0.9, np.floor(worst["f1"] * 20) / 20 - 0.02)
    for y, row in enumerate(rows):
        ax.plot([low, row["f1"]], [y, y], color=GRID, lw=1, zorder=1)
        ax.scatter(row["f1"], y, s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.text(row["f1"] + 0.004, y, vn(row["f1"], 3), va="center", ha="left", fontsize=9.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['name_vi']} ({r['support']})" for r in rows], color=INK, fontsize=9.5)
    ax.set_xlim(low, 1.0)
    comma_axis(ax.xaxis)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 trên tập kiểm thử")
    save(fig, "f1_tung_lop.png")


# --- 3. Ma trận nhầm lẫn -----------------------------------------------------------------------------------------

def figure_confusion(evidence: dict) -> None:
    confusion = evidence["test"]["confusion"]
    matrix = np.array(confusion["matrix"], dtype=float)
    names = confusion["names"]
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    off = matrix.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    title = (f"Nhầm nhiều nhất: {int(off[i, j])} ảnh {names[i]} bị gọi là {names[j]}" if off.max() > 0
             else "Không có ảnh kiểm thử nào bị xếp sai lớp")
    fig, ax = canvas(10, 9.2, title,
                     "Hàng là nhãn thật, cột là dự đoán. Số trong ô là số ảnh; màu đậm dần theo tỷ lệ trong hàng.",
                     left=0.27, right=0.985, bottom=1.85, top=1.0)
    ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for r in range(len(names)):
        for c in range(len(names)):
            if matrix[r, c] > 0:
                ax.text(c, r, int(matrix[r, c]), ha="center", va="center", fontsize=8.5,
                        color="white" if share[r, c] > 0.55 else INK)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=42, ha="right", rotation_mode="anchor", color=INK, fontsize=9)
    ax.set_yticklabels(names, color=INK, fontsize=9)
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=2)                       # khe trắng 2 px giữa các ô
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Dự đoán của mô hình")
    ax.set_ylabel("Nhãn thật")
    save(fig, "ma_tran_nham_lan.png")


# --- 4. Hiệu chỉnh xác suất --------------------------------------------------------------------------------------

def figure_calibration(evidence: dict) -> None:
    """Đường độ tin cậy, mỗi chấm có diện tích theo số ảnh của khoảng.

    ECE là trung bình có trọng số theo số ảnh, nên một khoảng 5 ảnh lệch xa đường chéo gần như không đóng góp;
    vẽ chấm bằng nhau sẽ làm người xem đọc nhầm. Cỡ chấm và số ảnh ghi cạnh chấm giữ cho hình nói đúng điều ECE nói.
    """
    calibration = evidence["calibration"]
    before = [b for b in calibration.get("bins_before", []) if b["count"] >= 5]
    after = [b for b in calibration.get("bins", []) if b["count"] >= 5]
    lines = [f"Trước hiệu chỉnh ECE = {vn(calibration['ece_before'])}."]
    if before:
        crowd = max(before, key=lambda b: b["count"])
        if crowd["accuracy"] > crowd["confidence"]:
            lines[0] = (f"Trước hiệu chỉnh ECE = {vn(calibration['ece_before'])}: mô hình tự báo thấp hơn thực tế "
                        f"({number(crowd['count'])} ảnh báo khoảng {pct(crowd['confidence'], 0)} nhưng đúng "
                        f"{pct(crowd['accuracy'], 0)}).")
    lines.append(f"Nhiệt độ T = {vn(calibration['temperature'], 2)} tìm trên dự đoán ngoài fold, áp nguyên lên tập kiểm thử.")
    lines.append("Diện tích chấm theo số ảnh trong khoảng; số cạnh chấm là số ảnh.")
    fig, ax = canvas(7.6, 6.9, f"Sau hiệu chỉnh, sai số xác suất (ECE) còn {vn(calibration['ece_after'])}",
                     "\n".join(lines), left=0.11, bottom=0.75, top=1.3)
    largest = max([b["count"] for b in before + after] or [1])
    lowest = 1.0
    for bins, label, colour, side in ((before, "Trước hiệu chỉnh", ORANGE, -1), (after, "Sau hiệu chỉnh", BLUE, 1)):
        if not bins:
            continue
        x = [b["confidence"] for b in bins]
        y = [b["accuracy"] for b in bins]
        sizes = [36 + 520 * (b["count"] / largest) ** 0.5 for b in bins]
        lowest = min(lowest, *x, *y)
        ax.plot(x, y, color=colour, lw=1.4, alpha=0.55, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        ax.scatter(x, y, s=sizes, color=colour, edgecolor="white", linewidth=2, zorder=3, label=label)
        for b, size in zip(bins, sizes):
            gap = (size / np.pi) ** 0.5 + 3                  # bán kính chấm (điểm in) cộng khoảng hở
            crowded = b["count"] >= 0.05 * largest          # chấm lớn ở góc trên: ghi số bên dưới cho khỏi chồng
            offset = (0, -gap) if crowded else (gap * side, 0)
            ax.annotate(number(b["count"]), (b["confidence"], b["accuracy"]), xytext=offset,
                        textcoords="offset points", ha="center" if crowded else ("right" if side < 0 else "left"),
                        va="top" if crowded else "center", fontsize=8.5, color=MUTED, zorder=4)
    start = max(0.0, np.floor(lowest * 10) / 10 - 0.05)
    ax.plot([start, 1], [start, 1], color=AXIS, lw=1, zorder=1)
    ax.text(start + 0.02, start + 0.035, "khớp hoàn toàn", color=MUTED, fontsize=9, rotation=45, rotation_mode="anchor")
    ax.set_xlim(start, 1.03)
    ax.set_ylim(start, 1.03)
    ax.set_aspect("equal")
    comma_axis(ax.xaxis, 1)
    comma_axis(ax.yaxis, 1)
    ax.set_xlabel("Xác suất mô hình tự báo (trung bình mỗi khoảng, khoảng có từ 5 ảnh)")
    ax.set_ylabel("Tỷ lệ đoán đúng thực tế")
    legend = ax.legend(loc="upper left", handletextpad=0.3, markerscale=0.6)
    for handle in legend.legend_handles:
        handle.set_sizes([60])
    save(fig, "hieu_chinh.png")


# --- 5. Ngưỡng tin cậy -------------------------------------------------------------------------------------------

def figure_selective(evidence: dict) -> None:
    selective = evidence["selective"]
    chosen, test = selective["threshold"], selective["test"]
    curve = sorted((p for p in selective["curve"] if p["accepted"]), key=lambda p: p["threshold"])
    fig, ax = canvas(
        9.2, 5.6,
        f"Ngưỡng {pct(chosen, 0)}: tự kết luận {pct(test['coverage'])} số ảnh kiểm thử, đúng {pct(test['accuracy'])}",
        f"Ngưỡng chọn trên dự đoán ngoài fold (mục tiêu đúng {pct(selective['target'], 0)}) rồi mới áp lên tập kiểm thử. "
        "Ảnh dưới ngưỡng chuyển cho người xem lại.",
        left=0.1, right=0.95, bottom=0.75, top=1.05,
    )
    x = [p["coverage"] for p in curve]
    y = [p["accuracy"] for p in curve]
    ax.plot(x, y, color=BLUE, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=2)
    ax.scatter(test["coverage"], test["accuracy"], s=80, color=BLUE, edgecolor="white", linewidth=2, zorder=4)
    ax.annotate(f"ngưỡng đang dùng {pct(chosen, 0)}", (test["coverage"], test["accuracy"]), xytext=(-10, -18),
                textcoords="offset points", ha="right", va="top", fontsize=9.5, color=INK)
    for point, align in ((curve[0], "right"), (curve[-1], "left")):
        if abs(point["threshold"] - chosen) < 0.03:
            continue
        ax.scatter(point["coverage"], point["accuracy"], s=44, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"ngưỡng {pct(point['threshold'], 0)}", (point["coverage"], point["accuracy"]),
                    xytext=(-8 if align == "right" else 8, 8), textcoords="offset points", ha=align, va="bottom",
                    fontsize=9, color=MUTED)
    span = max(y) - min(y)
    ax.set_ylim(min(y) - max(span * 0.25, 0.004), min(1.0, max(y) + max(span * 0.25, 0.004)))
    ax.set_xlim(min(x) - 0.03, min(1.0, max(x) + 0.03) if max(x) < 0.97 else 1.005)
    ax.xaxis.set_major_formatter(lambda value, _: pct(value, 0))
    ax.yaxis.set_major_formatter(lambda value, _: pct(value, 1))
    ax.set_xlabel("Tỷ lệ ảnh được tự kết luận (độ phủ)")
    ax.set_ylabel("Độ chính xác của nhóm được tự kết luận")
    save(fig, "nguong_tin_cay.png")


# --- 6. Điều kiện chụp -------------------------------------------------------------------------------------------

def figure_robustness(evidence: dict) -> None:
    robustness = evidence.get("robustness")
    if not robustness:
        return
    baseline = robustness["baseline"]
    tests = sorted(robustness["tests"], key=lambda t: t["levels"][-1]["accuracy"])
    hardest = tests[0]
    fig, ax = canvas(
        9.6, 1.9 + 0.62 * len(tests),
        f"Yếu nhất trước {hardest['label'].lower()}: còn {pct(hardest['levels'][-1]['accuracy'])} ở mức nặng "
        f"(ảnh gốc {pct(baseline)})",
        "Độ chính xác trên tập kiểm thử khi làm hỏng ảnh theo ba mức. Mỗi hàng là một kiểu hỏng thường gặp ngoài vườn.",
        left=0.31, right=0.83, bottom=0.65, top=1.05,
    )
    lowest = min(level["accuracy"] for test in tests for level in test["levels"])
    for y, test in enumerate(tests):
        values = [level["accuracy"] for level in test["levels"]]
        ax.plot([min(values + [baseline]), max(values + [baseline])], [y, y], color=GRID, lw=1.2, zorder=1)
        for value, colour in zip(values, ORDINAL):
            ax.scatter(value, y, s=72, color=colour, edgecolor="white", linewidth=2, zorder=3)
        ax.text(min(values) - 0.012, y, pct(min(values)), va="center", ha="right", fontsize=9.5)
    for level, colour in zip(tests[0]["levels"], ORDINAL):
        ax.scatter([], [], s=72, color=colour, label=f"Mức {level['label']}")
    ax.axvline(baseline, color=AXIS, lw=1, zorder=1)
    ax.text(baseline, len(tests) - 0.42, f"ảnh gốc {pct(baseline)} ", color=MUTED, fontsize=9, ha="right", va="bottom")
    ax.set_yticks(range(len(tests)))
    ax.set_yticklabels([f"{t['label']}\n{t['detail']}" for t in tests], color=INK, fontsize=9)
    ax.set_xlim(max(0.0, np.floor(lowest * 10) / 10 - 0.1), 1.0)
    ax.set_ylim(-0.6, len(tests) - 0.25)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(MultipleLocator(0.1 if lowest < 0.6 else 0.05))
    ax.xaxis.set_major_formatter(lambda value, _: pct(value, 0))
    ax.set_xlabel("Độ chính xác trên tập kiểm thử")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handletextpad=0.2)
    save(fig, "dieu_kien_chup.png")


# --- 7. Vùng mô hình dựa vào -------------------------------------------------------------------------------------

def figure_attention(evidence: dict, picks: tuple[str, ...]) -> None:
    from durian_leaf.serve import api
    from durian_leaf.serve.predictor import Predictor, decode_image, render_overlay

    if not api.MODEL_PATH.exists():
        return
    predictor = Predictor(api.MODEL_PATH, api.CARD_PATH)
    samples = json.loads((api.WEB_DIR / "samples" / "samples.json").read_text(encoding="utf-8"))["samples"]
    by_file = {sample["file"].split("/")[-1]: sample for sample in samples}
    chosen = [by_file[name] for name in picks if name in by_file]
    if not chosen:
        return
    attention = evidence.get("attention")
    subtitle = "Màu sáng là vùng ảnh đóng góp nhiều nhất cho lớp được chọn."
    if attention:
        subtitle += (f" Che {pct(attention['fraction'], 0)} vùng sáng nhất làm xác suất giảm {vn(attention['drop_top'], 2)}, "
                     f"che ngẫu nhiên chỉ giảm {vn(attention['drop_random'], 2)}.")
    columns = len(chosen)
    fig, axes = canvas(2.55 * columns, 6.75, "Mô hình nhìn vào đâu khi kết luận", subtitle,
                       left=0.02, right=0.98, bottom=0.15, top=1.3, nrows=2, ncols=columns,
                       gridspec_kw={"hspace": 0.04, "wspace": 0.05})
    for column, sample in enumerate(chosen):
        image = decode_image((api.WEB_DIR / sample["file"]).read_bytes())
        prediction = predictor.predict(image)
        key = predictor.classes[prediction.top]
        from durian_leaf.deep.taxonomy import CLASS_INFO

        overlay = render_overlay(image, prediction.attention(), max_side=720)
        for row, picture in enumerate((image, overlay)):
            ax = axes[row, column]
            ax.imshow(picture, aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
        mark = "đúng" if key == sample["key"] else f"nhãn thật: {sample['name_vi']}"
        axes[0, column].set_title(f"{CLASS_INFO[key].name_vi}\n{pct(float(prediction.probabilities.max()), 0)} · {mark}",
                                  fontsize=9.5, loc="left", pad=5)
    save(fig, "vung_chu_y.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attention", nargs="*", default=["algal_spot.jpg", "rhizoctonia_blight.jpg",
                                                           "field_gummosis.jpg", "field_mealybug.jpg"],
                        help="ảnh mẫu trong web/samples dùng cho hình vùng chú ý")
    args = parser.parse_args()
    evidence = json.loads((config.REPORTS_DIR / "evidence.json").read_text(encoding="utf-8"))
    if evidence.get("stub"):
        print("CẢNH BÁO: tệp bằng chứng đang là bản giả để dựng giao diện, hình vẽ ra không phải kết quả thật.")
    style()
    print("Ghi vào", config.FIGURES_DIR)
    figure_comparison(evidence)
    figure_per_class(evidence)
    figure_confusion(evidence)
    figure_calibration(evidence)
    figure_selective(evidence)
    figure_robustness(evidence)
    figure_attention(evidence, tuple(args.attention))


if __name__ == "__main__":
    main()
