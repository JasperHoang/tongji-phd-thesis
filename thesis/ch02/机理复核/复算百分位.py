"""复算第二章同起始状态应力扰动百分位，仅读取本地文件。"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INDEX = HERE / "起始尖端与失效单元.npz"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_sources(folder, data, failures):
    """可选项。用仓库原始事件表及冻结应力场校验输入。"""
    import pandas as pd

    file = folder / "诊断来源/events/events.parquet"
    field = folder / "分层输入/stress_field.npz"
    with np.load(field, allow_pickle=False) as source:
        values = source["stress_background_pa"].ravel()[data["sampled_node"]]
        require(np.array_equal(values, data["stress_background_pa"]), "冻结应力场取值不一致")
    columns = ["case_depth_m", "old_time_s", "cell_id", "parent_match",
               "cell_in_mesh", "event_type"]
    table = pd.read_parquet(file, columns=columns, engine="pyarrow")
    chosen = table.loc[(table.parent_match == "exact") & table.cell_in_mesh &
                       table.event_type.isin(["infeasible", "new_negative"])]
    groups = chosen.groupby(["case_depth_m", "old_time_s"], observed=True)
    require(len(groups) == len(failures), "起始状态数不一致")
    for k, g in groups:
        require(k in failures and np.array_equal(np.unique(g.cell_id), failures[k]),
                f"事件单元不一致 {k}")
    print("原始事件和冻结应力场校验通过。")


def run(folder=None):
    digest = hashlib.sha256(INDEX.read_bytes()).hexdigest()
    require(digest == "f505a593d19b25dc720c691d79ac1492aa27e1e900d1161d5d3f9f2e3475ec52",
            "尖端与失效单元索引校验失败")
    with np.load(INDEX, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    tips = np.cumsum(data["tip_id_delta"], dtype=np.int64)
    nodes = np.cumsum(data["node_delta"], dtype=np.int64)
    lookup = np.searchsorted(data["sampled_node"], nodes)
    require(np.array_equal(data["sampled_node"][lookup], nodes), "应力场索引不完整")
    stress = data["stress_background_pa"][lookup]
    require(np.isfinite(stress).all(), "应力值非有限")
    records = read_rows("同起始状态扰动_逐状态.csv")
    n = len(data["old_time_s"])
    require(len(records) == n, "逐状态表长度不一致")
    grouped = defaultdict(list)
    excluded, failure_map = {}, {}
    for i, row in enumerate(records):
        depth, time = int(data["injection_depth_m"][i]), float(data["old_time_s"][i])
        k = (depth, time)
        require(k == (float(row["injection_depth_m"]), float(row["old_time_s"]))
                and k not in failure_map, f"状态标识异常 {k}")
        lo, hi = data["tip_offset"][i:i+2]
        a, b = data["failure_offset"][i:i+2]
        failure_map[k] = failed = data["failure_id"][a:b]
        hit = np.isin(tips[lo:hi], failed)
        obs, ref = stress[lo:hi][hit], stress[lo:hi][~hit]
        counts = tuple(int(row[col]) for col in
                       ("number_failure_positions", "failed_old_tips", "reference_old_tips"))
        require(counts == (len(failed), len(obs), len(ref)), f"单元计数异常 {k}")
        if not len(obs) or not len(ref):
            require(not row["median_failed_percentile"], f"不应纳入状态 {k}")
            excluded[k] = (len(obs), len(ref), tuple(map(int, failed)))
            continue
        # 只与其余起始尖端比较。相同取值计半个，状态内取中位数。
        ranks = [(np.count_nonzero(ref < x) + 0.5 * np.count_nonzero(ref == x))
                 / len(ref) for x in obs]
        value = float(np.median(ranks))
        require(abs(value - float(row["median_failed_percentile"])) < 1e-12,
                f"状态百分位不一致 {k}")
        grouped[depth].append(value)

    five = read_rows("未纳入百分位计算的5个起始状态.csv")
    expected = {(int(r["注入位置_m"]), float(r["起始时刻_s"])):
                (int(r["其中属于起始尖端的单元数"]), int(r["其余起始尖端数"]),
                 tuple(map(int, r["失效单元编号_原始索引"].split("、")))) for r in five}
    require(excluded == expected and all(nf == 0 and nc > 0 for nf, nc, _ in excluded.values()),
            "未纳入状态或原因不一致")
    positions = read_rows("同起始状态扰动_逐位置.csv")
    require({int(float(r["injection_depth_m"])) for r in positions} == set(grouped),
            "位置清单不一致")
    for row in positions:
        vals = grouped[int(float(row["injection_depth_m"]))]
        require(len(vals) == int(row["eligible_states"]) and
                abs(float(np.median(vals)) - float(row["median_of_state_ranks"])) < 1e-12,
                "位置分组不一致")
    all_values = [x for values in grouped.values() for x in values]
    median = float(np.median(all_values))
    higher = sum(float(np.median(values)) > 0.5 for values in grouped.values())
    report = json.loads((HERE / "同起始状态扰动复核.json").read_text(encoding="utf-8-sig"))
    require((n, len(all_values), len(grouped), higher) ==
            (report["parent_archive_size"], report["usable_states"], report["cases"],
             report["case_level"]["higher"]), "汇总计数不一致")
    require(math.isclose(median, report["state_level"]["median"], rel_tol=0, abs_tol=1e-12),
            "状态中位数不一致")
    if folder is not None:
        check_sources(folder, data, failure_map)
    print(f"起始状态 {n}，排除 {len(excluded)}，可比较 {len(all_values)}。")
    print(f"状态百分位中位数 {median:.16f}，位置内中位数高于 0.5 的有 {higher}/{len(grouped)}。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-source", type=Path, metavar="证据目录",
                        help="用原始事件表和冻结应力场交叉检查，另需 pandas、pyarrow")
    run(parser.parse_args().check_source)
