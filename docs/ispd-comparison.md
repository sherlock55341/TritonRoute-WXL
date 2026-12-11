# ISPD 差分与配对测量

比较工具使用路由 runner 生成的 `result.json` 和年度评分适配器保留的原始报告。返回 0 表示已通过比较，1 表示检出退化或几何差异，2 表示证据不足或无效。结果文件和测量目录需要使用新路径。

## 评分差分

```bash
python3 tools/ispd_compare.py quality \
  --reference "$reference/result.json" "$reference/score/score.json" \
  --candidate "$candidate/result.json" "$candidate/score/score.json" \
  --output "$report_dir/quality.json"
```

命令核对本次输出 DEF、评分 DEF 和 LEF、原始 DEF、官方 guide、运行配置及 evaluator 版本。它通过评分适配器复核报告哈希并重新解析原始值。比较覆盖总分、年度评分表的原始值与各项罚分、评分器报告的连通性和 DRC 分类。所有指标的值越低越好。为同一配置重复添加等量的 `--reference` 和 `--candidate`，可以比较同一个种子的中位值和最大值。每个种子独立运行此命令。

## DEF 几何

构建命令使用基线构建产生的 vendored DEF parser 库。

```bash
c++ -std=c++17 -O2 -isystem module/def/5.8-p029/def \
  tools/ispd_compare_geometry.cpp \
  build/p0/original/module/def/5.8-p029/lib/libdef.a \
  -o build/p0/ispd_compare_geometry

python3 tools/ispd_compare.py geometry \
  "$reference/routed.def" "$candidate/routed.def" "$report_dir/geometry" \
  --original "$reference/input.def" \
  --normalizer build/p0/ispd_compare_geometry
```

比较将普通网的连通端子和路径、特殊网、固定路径、过孔定义、pins、单元放置、设计边界、rows、tracks、gcell grid、blockages 和 DEF 非默认规则按记录规范化。路径保留整数 DBU、层、宽度、端部扩展、via、mask 和 patch 内容，普通双端点线段允许端点互换。结果列出发生变化的记录，目录保留规范化文本和解析日志。给出原始输入时，比较同时核对上述设计清单，允许输出补充 DEF via 定义。该清单未覆盖所有 DEF 元数据或 LEF 几何。电气判定另用独立 evaluator。

原版在部分输出中重新声明了输入 LEF 已有的具名过孔。对每个配置已生成的 `original-geometry/geometry.json`，以下命令可复核这类差异。它核验两份二进制、输入及输出哈希，然后用整数 DBU 比较同名 LEF 与 DEF 声明的层、mask、矩形和多边形。原始严格比较的 verdict 单独保留。退出码 0 表示所复核配置的有效几何均一致，1 表示已确认存在几何差异，2 表示证据不足或声明超出支持范围。

复核时会使用同一份 normalizer 从三份原始 DEF 重新生成严格比较，并逐字段核对原报告。即使两份输出 DEF 的哈希正确，只要报告漏掉一条走线变化或清单明细不符，该配置也会标为待验证。

```bash
python3 tools/ispd_effective_vias.py "$case_root" "$report_dir/effective-vias.json" \
  --reference-binary "$original_router" --candidate-binary "$candidate_router" \
  --normalizer build/p0/ispd_compare_geometry
```

## 墙钟时间与峰值 RSS

机器上的 NUMA 节点与物理核以 `lscpu --extended=CPU,NODE,SOCKET,CORE` 为准。每批固定核与内存放置，避开共享机器上的其他路由、构建和评分作业。以下命令在 NUMA 节点 1、CPU 8 上运行一次配置。基线和候选使用相同 Release 工具链、编译选项和依赖。

```bash
numactl --membind=1 python3 tools/ispd_compare.py measure \
  ispd18_test1 "$report_dir/aa" --reference "$original_router" \
  --cpus 8 --threads 1 --mode guided --timeout 3600 --pairs 3

numactl --membind=1 python3 tools/ispd_compare.py measure \
  ispd18_test1 "$report_dir/ab" --reference "$original_router" \
  --candidate "$candidate_router" \
  --cpus 8 --threads 1 --mode guided --timeout 3600 --pairs 3

python3 tools/ispd_compare.py performance --noise "$report_dir/aa/batch.json" \
  --batch "$report_dir/ab/batch.json" --output "$report_dir/performance.json"
```

每边各预热一次，测量按 AB、BA 交替。A/A 时两边使用同一个二进制。测量数据包含每个样本的结果、哈希、运行先后和负载快照。原始结果的时间边界是 router 子进程启动和退出，RSS 来自相同进程。输入准备、DEF 解析和独立评分在计时区间外。

分别以原版和最近验收的版本作为 A 完成配对。发布时 A/A 和 A/B 各批次分别指定 `--pairs 9`，判定带 `--minimum-pairs 9`。首测和复测中任一批次样本不足时，报告在 `insufficient_batches` 中列出该批次和实际对数。其余指标通过时，总判定为待验证；已确认的退化仍判为失败。配对中位比在原始精度下必须不超过 1。AB 和 BA 的中位值若给出不同结论，且合并差异处于 A/A 波动所见范围内，输出待验证。复测前固定批次，使用 `--start-order BA` 选择相反起始顺序。同一机器的复测可添加 `--batch`。另一台机器的复测用 `--replicate NOISE_BATCH CANDIDATE_BATCH`，携带该机器上匹配的 A/A 测量。报告保留所有原始样本并合并配对判定。
