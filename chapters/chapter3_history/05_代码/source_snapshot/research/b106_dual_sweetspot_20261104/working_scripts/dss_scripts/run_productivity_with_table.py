"""用指定的地质版本层表运行你的 run_productivity.py，原代码一行不改。

  python -I run_productivity_with_table.py --layer-table data/layer_table_G1.csv -- \
      --cases all --proppant-dir <支撑剂批次目录> --tag batch134_G1

做法：导入 run_productivity 后，把其中的 load_layer_table 默认路径和 LAYER_TABLE（写入 summary.json 的 SHA）
换成 --layer-table；其余参数原样传给 run_productivity.main()。check_batch.py 只检查同一批次内层表 SHA 一致，不受影响。
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dss_common as c  # noqa: E402


def main() -> None:
    argv = sys.argv[1:]
    if "--layer-table" not in argv:
        raise SystemExit("需要 --layer-table <层表CSV>")
    i = argv.index("--layer-table")
    table = Path(argv[i + 1]).resolve()
    rest = argv[:i] + argv[i + 2:]
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not table.exists():
        raise SystemExit(f"层表不存在：{table}")
    sys.path.insert(0, str(c.PROD_CODE))
    import layer_props
    import run_productivity as rp
    orig = layer_props.load_layer_table
    rp.load_layer_table = lambda cfg, path=table: orig(cfg, path)
    rp.LAYER_TABLE = table
    sys.argv = [str(c.PROD_CODE / "run_productivity.py"), *rest]
    print(f"地质版本层表：{table}")
    rp.main()


if __name__ == "__main__":
    main()
