# 追踪文件索引（副本）

源文件位于 `数据/HazardsAndRobots/Corridors/`（该目录按项目约定不入库），此处为纯文本副本，便于在仓库内复核指标分母。
图片本身不入库；每张图的 sha256 记录在各 run 的 `metrics.json` → `provenance.image_sha256` 中。

> **与 `runs/` 下副本的关系**：`runs/**/manifest.csv` 是各次运行的原地清单（指标哈希指向它）；本目录是汇总副本，内容与源文件逐字节一致，sha256 见下表。两处职责不同：`runs/` 供溯源，本目录供一次性查阅。**改动时两处都要改，并更新本表。**

> 两份 `pixel_measurements_*.csv` 已按修正后的 `--mask-bottom 72`（排除 y≥440 的机身）重新生成，详见 [勘误.md](勘误.md)。

| 文件 | 行数 | sha256(前16) |
|---|---:|---|
| 勘误.md | 50 | 82d0679655a82ab5 |
| manifest_corridors_v1_frozen.csv | 36 | 9dabe1eb6ca375fa |
| pixel_measurements_v2dev.csv | 48 | c810399bdfd82e3f |
| pixel_measurements_v2eval.csv | 21 | c96d7db62cadb2f2 |
| v2_development_manifest.csv | 18 | 8bc19c1df7bf7673 |
| v2_door_manifest.csv | 6 | 5befe525ea653703 |
| v2_evaluation_manifest.csv | 12 | 96ea63979e4d036e |
| v2_regression_manifest.csv | 2 | 05cef3825c756819 |
| visual_audit_v2.csv | 20 | c8db18e0cda80fd0 |
| visual_audit_v2b.csv | 37 | 1eec9e0ea3fb9982 |
| protocol_v2_development.json | 16 | d6f900f2c8b69fe4 |
| protocol_v2_door.json | 13 | 80cddb5b1c58f3d7 |
| protocol_v2_evaluation.json | 14 | 6788f866f137901f |
| protocol_v2_regression.json | 10 | 6cd674e48e3e06be |
