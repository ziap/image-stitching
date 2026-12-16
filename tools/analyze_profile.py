# Panorama stitcher, CSC14120 Parallel Programming final project.
# Turns profiler output into a report on what limits V1.
#
# Authors: Bui Huy Giap, Tran Ly Nhat Hao
# Sources and references:
#   - G. Amdahl. Validity of the single processor approach to achieving large scale computing
#     capabilities. AFIPS 1967. (ceiling of each optimization)

"""python3 tools/analyze_profile.py <results_dir>

Reads, for every size and site found in results_dir:
  v0_<size>_<site>.txt                      profile_v0's output
  v1_<size>_<site>_{summary,stages,ops}.csv profile_v1 --csv
  nsys_<size>_{cuda_gpu_trace,cuda_api_trace,nvtx_pushpop_trace}.csv   optional
Writes summary.md, speedups.csv, costs.csv and scenarios.csv next to them.
Standard library only.
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

SIZES = ["small", "medium", "large"]
V0_ROW = re.compile(r"^\| (\S+) (.+?)( \*)? \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)% \|$")
V0_TOTAL = re.compile(r"^stitch_v0 end to end: ([\d.]+) ms")
PIPELINE = ["1", "2", "3", "4", "5", "6a", "6b"]

# Copies and the sort's steps, under the name they get in the report.
COPY_GROUPS = {
    "input_image": "Copy: input images to GPU",
    "blurred_level": "Copy: features to CPU",
    "keypoints": "Copy: features to CPU",
    "panorama": "Copy: panorama to CPU",
}
SORT_STEPS = {"sort_bit_flags", "sort_scan", "sort_scatter", "scan_clear"}  # nearly all clears are the sort's
SORT = "Kernel: top-K radix sort"
ALLOCATION = "Device allocation and release"
OVERHEAD = "Launch overhead and waiting (GPU stages)"


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_v0(path):
    stages, total = {}, None
    for line in Path(path).read_text().splitlines():
        if m := V0_ROW.match(line):
            stages[m[1]] = {"name": m[2], "ms": float(m[4])}
        elif m := V0_TOTAL.match(line):
            total = float(m[1])
    if set(stages) != set(PIPELINE) or total is None:
        raise ValueError(f"{path}: not a complete profile_v0 report")
    return stages, total


def costs_of(stages, ops):
    """Splits one V1 run's wall time into parts that do not overlap: {name: ms}."""
    costs = defaultdict(float)
    for op in ops:
        ms, name = float(op["total_ms"]), op["name"]
        if op["kind"] == "kernel":
            costs[SORT if name in SORT_STEPS else f"Kernel: {name}"] += ms
        elif op["kind"] == "copy":
            costs[COPY_GROUPS.get(name, "Copy: small (tables, counts)")] += ms
        else:
            costs[ALLOCATION] += ms
    for s in stages:
        inside = sum(float(s[k]) for k in ("kernel_ms", "copy_ms", "alloc_ms", "free_ms"))
        rest = float(s["wall_avg_ms"]) - inside
        costs[OVERHEAD if s["on_gpu"] == "1" else f"CPU: {s['stage']} {s['name']}"] += rest
    return dict(costs)


def mean_dicts(dicts):
    keys = {k for d in dicts for k in d}
    return {k: sum(d.get(k, 0.0) for d in dicts) / len(dicts) for k in keys}


def load(results):
    """Per size: site means of V0 and V1 times, cost split and launch counts."""
    data = {}
    for size in SIZES:
        runs = []
        for path in sorted(results.glob(f"v1_{size}_*_summary.csv")):
            prefix = str(path)[: -len("_summary.csv")]
            site = Path(prefix).name[len(f"v1_{size}_"):]
            v0_stages, v0_total = read_v0(results / f"v0_{size}_{site}.txt")
            stages, ops = read_csv(prefix + "_stages.csv"), read_csv(prefix + "_ops.csv")
            runs.append({
                "site": site,
                "summary": read_csv(path)[0],
                "v0": {k: v["ms"] for k, v in v0_stages.items()},
                "v0_total": v0_total,
                "v1": {s["stage"]: float(s["wall_avg_ms"]) for s in stages},
                "names": {s["stage"]: s["name"] for s in stages},
                "costs": costs_of(stages, ops),
                "sort_launches": sum(int(o["calls"]) for o in ops if o["name"] in SORT_STEPS),
                "ops": ops,
            })
        if not runs:
            continue
        number = lambda key: sum(float(r["summary"][key]) for r in runs) / len(runs)
        data[size] = {
            "sites": [r["site"] for r in runs],
            "runs": runs,
            "gpu": runs[0]["summary"]["gpu"],
            "v0": mean_dicts([r["v0"] for r in runs]),
            "v0_total": sum(r["v0_total"] for r in runs) / len(runs),
            "v1": mean_dicts([r["v1"] for r in runs]),
            "names": runs[0]["names"],
            "v1_total": number("end_to_end_avg_ms"),
            "v1_stages_total": number("stages_ms"),
            "costs": mean_dicts([r["costs"] for r in runs]),
            "launches": number("launches"),
            "sort_launches": sum(r["sort_launches"] for r in runs) / len(runs),
            "copied_mb": number("copied_bytes") / 1e6,
            "peak_mb": number("peak_bytes") / 1e6,
            "kernel_ms": number("kernel_ms"),
            "copy_ms": number("copy_ms"),
        }
    return data


def scenarios_of(d):
    """What could be attacked together: {idea: ms it could remove at most}."""
    c = d["costs"]
    total = lambda test: sum(ms for name, ms in c.items() if test(name))
    overhead = max(c.get(OVERHEAD, 0.0), 0.0)
    cpu = total(lambda n: n.startswith(("CPU: 3", "CPU: 4", "CPU: 5")))
    return {
        "Move stages 3-5 to the GPU (also removes the feature copy)": cpu + c.get("Copy: features to CPU", 0.0),
        "Faster top-K (sort kernels and their share of launch overhead)":
            c.get(SORT, 0.0) + overhead * d["sort_launches"] / d["launches"],
        "Faster detection kernels (all of stage 2 except the sort)":
            total(lambda n: n in {f"Kernel: {k}" for k in (
                "fast_corners", "harris_scores", "local_maxima", "candidate_scan", "gather_candidates", "take_strongest")}),
        "Faster preprocessing kernels": total(lambda n: n in {f"Kernel: {k}" for k in (
            "to_gray", "downscale", "blur_horizontal", "blur_vertical")}),
        "Faster warp + blend kernel": total(lambda n: n in {"Kernel: warp_blend", "Kernel: canvas_clear"}),
        "Reuse device memory instead of allocating it every run": c.get(ALLOCATION, 0.0),
        "Faster or overlapped input and panorama copies (pinned memory, streams)":
            c.get("Copy: input images to GPU", 0.0) + c.get("Copy: panorama to CPU", 0.0),
    }


def ceiling(cost, total):
    """Amdahl: speedup of the whole run if this cost vanished."""
    cost = max(cost, 0.0)
    return total / (total - cost) if cost < total else float("inf")


# ---- nsys ---------------------------------------------------------------------

UNITS = {"ns": 1.0, "us": 1e3, "μs": 1e3, "ms": 1e6, "s": 1e9}


def read_trace(path):
    """Rows of an nsys trace report as (start_ns, end_ns, name)."""
    rows = read_csv(path)
    if not rows:
        return []

    def column(prefix):
        for c in rows[0]:
            if m := re.match(rf"{prefix} ?\((\w+)\)$", c):
                return c, UNITS[m[1]]
        raise ValueError(f"{path}: no '{prefix}' column in {list(rows[0])}")

    (start, start_unit), (duration, duration_unit) = column("Start"), column("Duration")
    out = []
    for r in rows:
        if not r[start] or not r[duration]:
            continue
        begin = float(r[start]) * start_unit
        out.append((begin, begin + float(r[duration]) * duration_unit, r["Name"].strip().lstrip(":")))
    return out


def union_length(intervals):
    length, reached = 0.0, float("-inf")
    for begin, end in sorted(intervals):
        length += max(0.0, end - max(begin, reached))
        reached = max(reached, end)
    return length


def analyze_nsys(results, size):
    """GPU busy and idle time and CUDA API time inside the "run" range, in ms."""
    prefix = results / f"nsys_{size}"
    runs = [r for r in read_trace(f"{prefix}_nvtx_pushpop_trace.csv") if r[2] == "run"]
    if len(runs) != 1:
        raise ValueError(f"{prefix}: expected one 'run' range, found {len(runs)}")
    begin, end, _ = runs[0]
    within = lambda rows: [r for r in rows if r[0] >= begin and r[1] <= end]
    gpu = within(read_trace(f"{prefix}_cuda_gpu_trace.csv"))
    api = defaultdict(lambda: [0, 0.0])
    for b, e, name in within(read_trace(f"{prefix}_cuda_api_trace.csv")):
        key = re.sub(r"_v\d+$", "", name)
        api[key][0] += 1
        api[key][1] += (e - b) / 1e6
    busy = union_length([(b, e) for b, e, _ in gpu]) / 1e6
    run = (end - begin) / 1e6
    return {"run_ms": run, "busy_ms": busy, "idle_ms": run - busy, "activities": len(gpu),
            "api": {k: (n, ms) for k, (n, ms) in sorted(api.items(), key=lambda kv: -kv[1][1])}}


# ---- Report ---------------------------------------------------------------------


def table(header, rows):
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in [header, align, *rows]) + "\n"


def speedup(before, after):
    return f"{before / after:.1f}x" if after > 0 else "-"


def write_report(results):
    results = Path(results)
    data = load(results)
    if not data:
        raise SystemExit(f"no v1_*_summary.csv files in {results}")
    sizes = list(data)
    md = ["# V1 profile\n"]
    md.append(f"GPU: {data[sizes[0]]['gpu']}. Means over {', '.join(data[sizes[0]]['sites'])}. "
              "V0 and V1 were measured in the same session.\n")

    md.append("## Speedup over V0\n")
    rows = []
    for stage in PIPELINE:
        row = [f"{stage} {data[sizes[0]]['names'][stage]}"]
        for size in sizes:
            a, b = data[size]["v0"][stage], data[size]["v1"][stage]
            row += [f"{a:.2f}", f"{b:.2f}", speedup(a, b)]
        rows.append(row)
    for stage, name in data[sizes[0]]["names"].items():
        if stage not in PIPELINE:
            rows.append([f"{stage} {name}"] + [x for s in sizes for x in ("-", f"{data[s]['v1'][stage]:.2f}", "-")])
    rows.append(["**End to end, no probes**"] + [x for s in sizes for x in (
        f"{data[s]['v0_total']:.2f}", f"{data[s]['v1_total']:.2f}", f"**{speedup(data[s]['v0_total'], data[s]['v1_total'])}**")])
    header = ["Stage"] + [h for s in sizes for h in (f"{s} V0 (ms)", f"{s} V1 (ms)", f"{s} speedup")]
    md.append(table(header, rows))
    with open(results / "speedups.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *[[c.strip("*") for c in r] for r in rows]])

    md.append("## Where V1's time goes\n")
    md.append("Parts don't overlap and add up to the stages' wall time. The ceiling is the end-to-end speedup over V1 "
              "if that part took no time at all.\n")
    last = sizes[-1]
    names = sorted({n for s in sizes for n in data[s]["costs"]}, key=lambda n: -data[last]["costs"].get(n, 0.0))
    header = ["Part"] + [h for s in sizes for h in (f"{s} (ms)", f"{s} share", f"{s} ceiling")]
    rows = []
    for n in names:
        row = [n]
        for s in sizes:
            ms, total = data[s]["costs"].get(n, 0.0), data[s]["v1_stages_total"]
            row += [f"{ms:.3f}", f"{100 * ms / total:.1f}%", f"{ceiling(ms, total):.2f}x"]
        rows.append(row)
    md.append(table(header, rows))
    with open(results / "costs.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])

    md.append("## Candidates for the next versions\n")
    md.append(f"Ranked at {last}. These are upper bounds, and some overlap with each other: no optimization removes "
              "all of its cost.\n")
    scenarios = {s: scenarios_of(data[s]) for s in sizes}
    rows = []
    for n in sorted(scenarios[last], key=lambda n: -scenarios[last][n]):
        row = [n]
        for s in sizes:
            ms, total = scenarios[s][n], data[s]["v1_stages_total"]
            row += [f"{ms:.2f}", f"{100 * ms / total:.1f}%", f"{ceiling(ms, total):.2f}x"]
        rows.append(row)
    header = ["Idea"] + header[1:]
    md.append(table(header, rows))
    with open(results / "scenarios.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])

    md.append("## Totals\n")
    md.append(table(["Per run"] + sizes, [
        ["Kernel time (ms)"] + [f"{data[s]['kernel_ms']:.2f}" for s in sizes],
        ["Copy time (ms)"] + [f"{data[s]['copy_ms']:.2f}" for s in sizes],
        ["Data copied (MB)"] + [f"{data[s]['copied_mb']:.1f}" for s in sizes],
        ["Launches"] + [f"{data[s]['launches']:.0f}" for s in sizes],
        ["of which the sort's"] + [f"{data[s]['sort_launches']:.0f}" for s in sizes],
        ["Peak device memory (MB)"] + [f"{data[s]['peak_mb']:.1f}" for s in sizes],
        ["Stages with probes / end to end without"] + [f"{data[s]['v1_stages_total'] / data[s]['v1_total']:.2f}" for s in sizes],
    ]))
    md.append("The last row is the cost of measuring: near 1, the stage times can be trusted.\n")

    nsys = {}
    md.append("## GPU utilization (nsys, one run of one site)\n")
    for s in sizes:
        try:
            nsys[s] = analyze_nsys(results, s)
        except (OSError, ValueError, KeyError) as e:
            md.append(f"- {s}: no nsys analysis ({type(e).__name__}: {e})\n")
    if nsys:
        have = list(nsys)
        md.append(table(["Per run"] + have, [
            ["Run (ms)"] + [f"{nsys[s]['run_ms']:.2f}" for s in have],
            ["GPU busy (ms)"] + [f"{nsys[s]['busy_ms']:.2f}" for s in have],
            ["GPU idle (ms)"] + [f"{nsys[s]['idle_ms']:.2f}" for s in have],
            ["GPU idle"] + [f"{100 * nsys[s]['idle_ms'] / nsys[s]['run_ms']:.1f}%" for s in have],
        ]))
        for s in have:
            md.append(f"CUDA calls that took the most host time, {s}:\n")
            md.append(table(["Call", "Count", "Total (ms)"],
                            [[k, n, f"{ms:.3f}"] for k, (n, ms) in list(nsys[s]["api"].items())[:8]]))
        md.append("nsys slows every call down a little; use these for proportions, not as timings.\n")

    (results / "summary.md").write_text("\n".join(md))
    return data, scenarios, nsys


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 tools/analyze_profile.py <results_dir>")
    write_report(sys.argv[1])
    print((Path(sys.argv[1]) / "summary.md").read_text())
