"""Render preregistered C−B extreme pairs from observed native simulation records."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


ROOT = Path(__file__).resolve().parent
COHORTS = ("original", "holdout")
ARMS = ("B", "C")
INK = "#172635"
COLORS = {"B": "#b64a15", "C": "#145c9e"}
DIRECTIONS = np.array(((0, 1), (1, 0), (0, -1), (-1, 0)))
DIRECTION_NAMES = ("北", "东", "南", "西")
ACTIONS = {"forward": "前进", "left": "左转", "right": "右转", "stop": "停止"}
BASE = "#788695"
PALE = "#dfe9f1"
SHARED_NEW = "#287f65"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(test, message):
    if not test:
        raise ValueError(message)


def rows_for_extremes(results):
    pairs, unavailable = [], []
    for cohort in COHORTS:
        table = results / cohort / "paired_metrics.csv"
        summary = read_json(results / cohort / "summary.json")
        require(digest(table) == summary["result_sha256"][table.name], f"Modified ranking table {table}")
        rows = read_csv(table)
        matched = [row for row in rows if row["contrast"] == "C-B" and row["checkpoint"] == "last_common"]
        require(len(matched) == 4 and len({row["layout"] for row in matched}) == 4,
                f"{cohort} must record all four C−B pairs")
        for row in matched:
            require(row["cohort"] == cohort, "Pair cohort mismatch")
            if row["paired_available"].lower() != "true":
                unavailable.append({"cohort": cohort, "layout": row["layout"]})
                continue
            require(row["left_arm"] == "C" and row["right_arm"] == "B",
                    f"Reversed contrast in {row['layout']}")
            require(row["left_paid"] == row["right_paid"], f"Unequal figure clock in {row['layout']}")
            change = float(row["delta_F1_scene_05cm_pp"])
            require(math.isfinite(change) and math.isclose(
                change, 100 * (float(row["left_F1_scene_05cm"]) - float(row["right_F1_scene_05cm"])),
                abs_tol=1e-10), f"Invalid reported F1 delta in {row['layout']}")
            pairs.append((change, row["layout"], cohort, row))
    require(len({row[1] for row in pairs}) == len(pairs), "Layout identifier is not unique across cohorts")
    high = sorted(pairs, key=lambda entry: (-entry[0], entry[1]))
    low = sorted(pairs, key=lambda entry: (entry[0], entry[1]))
    if not high:
        return [], unavailable
    high_case = ("maximum", high[0][3])
    if len(high) == 1:
        return [high_case], unavailable
    lowest_distinct = next(entry for entry in low if entry[1] != high[0][1])
    return [high_case, ("minimum", lowest_distinct[3])], unavailable


def world_xy(poses, shape, resolution):
    poses = np.asarray(poses, dtype=int)
    return np.column_stack(((poses[:, 1] + .5) * resolution,
                            (shape[0] - poses[:, 0] - .5) * resolution))


@dataclass
class Case:
    role: str
    row: dict
    divergence: dict
    maps: dict
    traces: dict
    decisions: dict
    sources: dict

    @property
    def clock(self):
        return int(self.maps["clock"])

    @property
    def first(self):
        return int(self.maps["first"])

    @property
    def resolution(self):
        return float(self.maps["resolution"])

    @property
    def shape(self):
        return self.maps["belief"].shape

    @property
    def layout(self):
        return self.row["layout"]

    def xy(self, poses):
        return world_xy(poses, self.shape, self.resolution)

    def trajectory(self, arm):
        return [self.maps["anchor"].tolist()] + [
            [*row["position"], row["heading"]] for row in self.traces[arm]
        ]

    def extent(self):
        known = self.maps["before"] | self.maps["control"] | self.maps["treatment"]
        points = self.maps["points"][known, :2]
        combined = [points, self.xy(self.trajectory("B")), self.xy(self.trajectory("C"))]
        combined += [self.xy(option["outbound_states"]) for option in self.decisions.values()]
        xy = np.concatenate(combined, axis=0)
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        return (lo + hi) / 2, float((hi - lo).max() + 1.2)


def load_case(role, row, results, study):
    directory = results / row["cohort"]
    paths = {name: directory / name for name in ("paired_metrics.csv", "episodes.csv", "first_divergence.json", "summary.json")}
    summary = read_json(paths["summary.json"])
    for name in ("paired_metrics.csv", "episodes.csv", "first_divergence.json"):
        require(digest(paths[name]) == summary["result_sha256"][name], f"Modified evaluator output {paths[name]}")
    matched = [rec for rec in read_json(paths["first_divergence.json"])["pairs"]
               if rec["layout"] == row["layout"] and rec["contrast"] == "C-B"]
    require(len(matched) == 1, "Missing unique first divergence record")
    divergence = matched[0]
    membership = directory / "surface_membership" / f"{row['layout']}.npz"
    paths["surface_membership"] = membership
    with np.load(membership, allow_pickle=False) as archive:
        maps = {key: archive[key] for key in archive.files}
    surface_keys = ("before", "control", "treatment")
    require(maps["points"].ndim == 2 and maps["points"].shape[1] == 3
            and np.isfinite(maps["points"]).all() and maps["belief"].ndim == 2
            and all(maps[key].shape == (len(maps["points"]),) and maps[key].dtype == np.bool_
                    for key in surface_keys), f"Malformed evaluated surfaces in {row['layout']}")
    freeze_file = study / f"{row['cohort'].upper()}_FREEZE.json"
    freeze = read_json(freeze_file)
    require(digest(freeze_file) == summary["provenance"]["freeze_sha256"], "Figure input freeze changed")
    reference = Path(freeze["scene_root"]) / "evaluator_references" / row["layout"] / "fixed_reference.npz"
    require(digest(reference) == freeze["evaluator_files"][str(reference)], "Modified fixed surface reference")
    with np.load(reference, allow_pickle=False) as archive:
        require(np.array_equal(maps["points"], archive["all"]), "Figure points differ from fixed reference")
    paths["cohort_freeze"] = freeze_file
    paths["fixed_reference"] = reference
    paid, first = int(maps["clock"]), int(maps["first"])
    require(paid == int(row["left_paid"]) == divergence["matched_final_paid"]
            and first == divergence["same_map_before_paid"] and 0 <= first <= paid,
            f"Surface archive clock differs from row for {row['layout']}")
    diff = divergence["matched_surface_difference"]
    require(diff["left_only"] == int((maps["treatment"] & ~maps["control"]).sum())
            and diff["right_only"] == int((maps["control"] & ~maps["treatment"]).sum()),
            f"Surface membership differs from first-divergence counts for {row['layout']}")
    for arm, field, index in (("B", "control", "right"), ("C", "treatment", "left")):
        require(int((~maps["before"] & maps[field]).sum()) == divergence[index]["new_reference_samples"],
                f"Post-fork surface increments differ for {row['layout']} {arm}")
    episodes = [rec for rec in read_csv(paths["episodes.csv"])
                if rec["layout"] == row["layout"] and rec["arm"] in ARMS]
    require(len(episodes) == 2 and {ep["arm"] for ep in episodes} == set(ARMS),
            "Missing native B/C episode for figure")
    traces = {}
    for episode in episodes:
        arm = episode["arm"]
        output = Path(episode["run"]).resolve()
        want = study / "execution" / row["cohort"] / row["layout"] / arm
        require(output.name == "run" and output.parent.parent == want and output.parent.name.startswith("attempt_"),
                f"Unexpected episode path {output}")
        native = output / "manifest.json"
        steps = output / "steps.json"
        beliefs = output / "observed_belief_trace.npz"
        manifest = read_json(native)
        require(digest(native) == episode["manifest_sha256"]
                and digest(steps) == manifest["files_sha256"]["steps.json"]
                and digest(beliefs) == manifest["files_sha256"]["observed_belief_trace.npz"]
                and int(episode["actual_paid"]) >= paid,
                f"Changed native endpoint or path for {row['layout']} {arm}")
        with np.load(beliefs, allow_pickle=False) as archive:
            require(np.array_equal(maps["belief"], archive["belief"][first]), "Plot background differs from native common map")
        trace = read_json(steps)[:paid]
        require([item["step"] for item in trace] == list(range(1, paid + 1)), "Missing charged trace samples")
        traces[arm] = trace
        paths[f"{arm}_native_manifest"] = native
        paths[f"{arm}_native_steps"] = steps
        paths[f"{arm}_native_belief"] = beliefs
    require(paid == min(int(ep["actual_paid"]) for ep in episodes), "Not the C/B last common native clock")
    motion = divergence["first_executed_difference_paid"]
    if motion is not None:
        require(first < motion <= paid, "Executed divergence outside the plotted record")
        for arm in ARMS:
            trace = traces[arm]
            index = "left" if arm == "C" else "right"
            directional = divergence[index]["directional_depth_observations"]
            require([frame["step"] for frame in directional] == list(range(first + 1, paid + 1))
                    and all(frame["depth_values_sha256"] == trace[frame["step"] - 1]["depth_values_sha256"]
                            and frame["heading"] == trace[frame["step"] - 1]["heading"]
                            and frame["position"] == trace[frame["step"] - 1]["position"]
                            and frame["action"] == trace[frame["step"] - 1]["action"] for frame in directional),
                    "Rendered heading is unbound to its measured depth frame")
    decisions = {}
    if decision := divergence["first_scored_route_difference"]:
        require(decision["paid_before"] == first, "First scored route and common-map clocks differ")
        selected = decision["chosen_candidate_id_by_arm"]
        candidates = {entry["candidate_id"]: entry for entry in decision["candidate_rows"]}
        for arm in ARMS:
            option = candidates[selected[arm]]
            require(option["outbound_states"] and len(option["outbound_states"]) == len(option["outbound_actions"]) + 1,
                    "Malformed predicted outbound route")
            decisions[arm] = option
        if captured := decision.get("surface_prediction_file"):
            run = paths["C_native_manifest"].parent
            atlas = (run / captured).resolve()
            require(atlas.is_relative_to(run)
                    and digest(atlas) == decision["surface_prediction_sha256"]
                    and decision["surface_prediction_sha256"] == read_json(paths["C_native_manifest"])["files_sha256"][captured],
                    "Selected planned-surface forecast is not bound to the native run")
            paths["C_planned_surface_forecasts"] = atlas
    sources = {name: {"path": str(path.relative_to(study) if path.is_relative_to(study) else path),
                      "sha256": digest(path)} for name, path in paths.items()}
    return Case(role, row, divergence, maps, traces, decisions, sources)


def setup_axis(ax, case, center, span):
    n, m = case.shape
    resolution = case.resolution
    ax.imshow(case.maps["belief"], cmap=ListedColormap(["#f5f7f9", "#ffffff", "#aebbc8"]),
              norm=BoundaryNorm([-1.5, -.5, .5, 1.5], 3), origin="upper", interpolation="nearest",
              extent=(0, m * resolution, 0, n * resolution), zorder=0)
    ax.set_xlim(center[0] - span / 2, center[0] + span / 2)
    ax.set_ylim(center[1] - span / 2, center[1] + span / 2)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(colors="#667787", labelsize=7, length=2.5, width=.6)
    for border in ax.spines.values():
        border.set_color("#b4c0cc")
        border.set_linewidth(.65)
    ax.set_xlabel("x（米）", color="#586a7b", labelpad=4)
    ax.set_ylabel("y（米）", color="#586a7b", labelpad=2)


def path_line(ax, xy, *, color, style="-", alpha=1, width=1.8, zorder=4):
    ax.plot(xy[:, 0], xy[:, 1], color=color, linestyle=style, alpha=alpha, lw=width,
            solid_capstyle="round", dash_capstyle="round", zorder=zorder)


def location(ax, xy, marker, color, size, zorder=8, fill=True):
    ax.scatter(*xy, marker=marker, facecolors=color if fill else "none",
               edgecolors="white" if fill else color, linewidths=.85, s=size, zorder=zorder)


def draw_planned(ax, case, span):
    if not case.decisions:
        ax.text(.04, .96, "同图首选分歧未记录", transform=ax.transAxes,
                ha="left", va="top", fontsize=9, color=INK,
                bbox={"facecolor": "white", "edgecolor": PALE, "pad": 5})
        return
    targets = []
    for arm in ARMS:
        option = case.decisions[arm]
        xy = case.xy(option["outbound_states"])
        path_line(ax, xy, color=COLORS[arm], style=(0, (2.8, 2.2)), width=1.6)
        location(ax, xy[-1], "s", COLORS[arm], 39)
        heading = option["outbound_states"][-1][2]
        heading_arrows(ax, xy, [-1], [item[2] for item in option["outbound_states"]], arm, span)
        targets.append(f"{arm} 终点朝{DIRECTION_NAMES[heading]}")
    source = case.xy([case.divergence["first_scored_route_difference"]["start_pose"]])[0]
    location(ax, source, "D", INK, 42)
    ax.text(.04, .96, f"共同地图 p{case.first}\n" + "   ".join(targets), transform=ax.transAxes, va="top", fontsize=9, color=INK,
            bbox={"facecolor": "white", "edgecolor": PALE, "pad": 4})


def heading_arrows(ax, grid_xy, selected, headings, arm, span):
    locations = grid_xy[selected]
    vectors = DIRECTIONS[np.asarray(headings, dtype=int)[selected]] * (span * .033)
    ax.quiver(locations[:, 0], locations[:, 1], vectors[:, 0], vectors[:, 1],
              angles="xy", scale_units="xy", scale=1, color=COLORS[arm], zorder=8,
              width=.005, headwidth=3.8, headlength=4.9, minlength=.3,
              edgecolor="white", linewidth=.32)


def draw_executed(ax, case, span):
    motion = case.divergence["first_executed_difference_paid"]
    paths = {arm: case.trajectory(arm) for arm in ARMS}
    common = case.xy(paths["B"][:motion] if motion is not None else paths["B"])
    path_line(ax, common, color=BASE, width=2.1)
    location(ax, common[0], "o", INK, 37)
    if motion is None:
        ax.text(.04, .96, f"执行至 p{case.clock} 未分歧", transform=ax.transAxes, va="top",
                fontsize=9, color=INK, bbox={"facecolor": "white", "edgecolor": PALE, "pad": 4})
        return
    location(ax, common[-1], "D", INK, 38)
    rows = []
    for arm in ARMS:
        pose = paths[arm]
        xy = case.xy(pose)
        path_line(ax, xy[motion - 1:], color=COLORS[arm],
                  style="-." if arm == "B" else "-", width=1.85)
        location(ax, xy[-1], "s", COLORS[arm], 32)
        chosen = np.unique(np.linspace(motion, case.clock, min(6, case.clock - motion + 1), dtype=int))
        heading_arrows(ax, xy, chosen, [entry[2] for entry in pose], arm, span)
        row = case.traces[arm][motion - 1]
        rows.append(f"{arm} {ACTIONS.get(row['action'], row['action'])} · 相机朝{DIRECTION_NAMES[row['heading']]}")
    ax.text(.04, .96, f"首次动作分歧 p{motion}\n" + "   ".join(rows), transform=ax.transAxes, va="top",
            fontsize=8.5, color=INK, linespacing=1.35,
            bbox={"facecolor": "white", "edgecolor": PALE, "pad": 4, "alpha": .97})


def draw_surfaces(ax, case):
    before, b, c = (case.maps[key] for key in ("before", "control", "treatment"))
    points = case.maps["points"]
    groups = [
        (before, "#9aa7b4", 2.6, .31),
        (~before & b & c, SHARED_NEW, 3.8, .63),
        (~before & b & ~c, COLORS["B"], 5.7, .72),
        (~before & c & ~b, COLORS["C"], 5.7, .72),
    ]
    for order, (selected, color, size, alpha) in enumerate(groups, 2):
        ax.scatter(points[selected, 0], points[selected, 1], s=size, c=color, alpha=alpha,
                   linewidths=0., rasterized=True, zorder=order)
    left, right = case.divergence["left"], case.divergence["right"]
    ax.text(.04, .96, f"新增匹配面积  B {right['new_reference_area_m2']:.2f} m²  ·  C {left['new_reference_area_m2']:.2f} m²",
            transform=ax.transAxes, va="top", fontsize=8.5, color=INK,
            bbox={"facecolor": "white", "edgecolor": PALE, "pad": 4, "alpha": .97})


def make_figure(case, center, span, directory, total):
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Droid Sans Fallback"], "font.size": 8.5,
                         "pdf.fonttype": 42, "axes.unicode_minus": False, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 6.2), facecolor="white")
    fig.subplots_adjust(left=.068, right=.979, bottom=.245, top=.805, wspace=.21)
    ordinal = "最大" if case.role == "maximum" else "最小"
    for ax, title in zip(axes, ("（a）同图候选去程", "（b）实际轨迹与相机方向", "（c）参考表面匹配")):
        setup_axis(ax, case, center, span)
        ax.set_title(title, loc="left", fontsize=11.2, fontweight="bold", pad=7, color=INK)
    draw_planned(axes[0], case, span)
    draw_executed(axes[1], case, span)
    draw_surfaces(axes[2], case)
    title = f"C−B 表面 F1 差值{ordinal}的案例"
    if total == 1:
        title = "C−B 的唯一可比案例"
    fig.text(.068, .949, title, fontsize=20, weight="bold", va="top")
    scope = "原四楼" if case.row["cohort"] == "original" else "跨起点验证"
    fig.text(.068, .889, f"{scope}   /   {case.layout}   /   最后共同步 p{case.clock}"
             f"   /   ΔF1 {float(case.row['delta_F1_scene_05cm_pp']):+.3f} 个百分点",
             color="#526779", va="top", fontsize=10.3)
    route_handles = [
        Line2D([0], [0], color=BASE, lw=2, label="共同轨迹"),
        Line2D([0], [0], color=COLORS["B"], lw=2, label="B 沿途未知"),
        Line2D([0], [0], color=COLORS["C"], lw=2, label="C 加表面重观测"),
        Line2D([0], [0], color=INK, lw=0, marker="D", markersize=5, label="分歧位置"),
        Line2D([0], [0], color=INK, lw=0, marker="s", markersize=5, label="路线终点"),
    ]
    fig.legend(handles=route_handles, loc="upper left", bbox_to_anchor=(.062, .203), ncols=5,
               frameon=False, handlelength=1.5, columnspacing=1.5, fontsize=8.1)
    surface_handles = [
        Line2D([0], [0], color=color, lw=0, marker="o", markersize=4.4, label=label)
        for color, label in (("#9aa7b4", "分歧前已匹配"), (SHARED_NEW, "两组均新增"),
                             (COLORS["B"], "仅 B 新增"), (COLORS["C"], "仅 C 新增"))
    ]
    fig.legend(handles=surface_handles, loc="upper left", bbox_to_anchor=(.062, .163), ncols=4,
               frameon=False, handlelength=.8, columnspacing=1.5, fontsize=8.1)
    fig.text(.068, .088,
             f"按八个登记起点中实际可比的 {total} 对排序。排序量为最后共同步的 C−B 全场景 F1@5 cm，同分按起点标识排序。每幅地图边长 {span:g} 米。"
             "\n图（a）的虚线为候选去程，图（b）的箭头来自对应深度帧的实际朝向。图（c）为固定参考点在 5 cm 匹配范围内的俯视投影。",
             color="#526779", fontsize=8.25, va="top", linespacing=1.45)
    outputs = []
    for suffix in ("pdf", "png"):
        file = directory / f"case_{case.role}.{suffix}"
        fig.savefig(file, dpi=240, facecolor="white")
        outputs.append(file)
    plt.close(fig)
    return outputs


def render(study=ROOT, output=None):
    study = study.resolve()
    results = study / "results"
    output = (output or results / "figures").resolve()
    protocol = read_json(study / "PROTOCOL.json")
    require("maximum and minimum" in protocol["case_selection"] and "last common paid" in protocol["case_selection"],
            "Plot ranking and prospective protocol differ")
    selected, missing = rows_for_extremes(results)
    cases = [load_case(role, row, results, study) for role, row in selected]
    extents = [case.extent() for case in cases]
    span = math.ceil(max(item[1] for item in extents) * 2) / 2 if extents else None
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"registered_pairs": 8, "available_C_minus_B_pairs": 8 - len(missing), "missing": missing,
               "case_selection": protocol["case_selection"], "prospective_protocol_sha256": digest(study / "PROTOCOL.json"),
               "ranking_tables_sha256": {cohort: digest(results / cohort / "paired_metrics.csv") for cohort in COHORTS},
               "comparison": "C−B scene F1 at last common actual paid step",
               "same_scale_m": span, "cases": []}
    if cases:
        font = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
        if font.is_file():
            font_manager.fontManager.addfont(font)
        require(any(entry.name == "Droid Sans Fallback" for entry in font_manager.fontManager.ttflist),
                "Missing Simplified Chinese TrueType fallback font")
    for case, (center, _) in zip(cases, extents, strict=True):
        created = make_figure(case, center, span, output, receipt["available_C_minus_B_pairs"])
        first_action = case.divergence["first_executed_difference_paid"]
        before, b, c = (case.maps[key] for key in ("before", "control", "treatment"))
        receipt["cases"].append({"role": case.role, "cohort": case.row["cohort"], "layout": case.layout,
                                 "matched_clock": case.clock, "delta_F1_pp": float(case.row["delta_F1_scene_05cm_pp"]),
                                 "first_scored_route_difference": case.first if case.decisions else None,
                                 "first_executed_difference": first_action,
                                 "first_executed_actions": {
                                     arm: {key: case.traces[arm][first_action - 1][key] for key in
                                           ("action", "position", "heading", "depth_values_sha256")}
                                     for arm in ARMS} if first_action is not None else None,
                                 "surface_sample_counts_shown": {"pre_split_matched": int(before.sum()),
                                     "new_common": int((~before & b & c).sum()),
                                     "new_B_only": int((~before & b & ~c).sum()),
                                     "new_C_only": int((~before & c & ~b).sum())},
                                 "viewport_center_m": center.tolist(), "sources": case.sources,
                                 "figures": {file.name: digest(file) for file in created}})
    (output / "CASE_SELECTION.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return receipt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for picked in render(args.study, args.out)["cases"]:
        print(picked["role"], picked["layout"], picked["matched_clock"], picked["delta_F1_pp"])
