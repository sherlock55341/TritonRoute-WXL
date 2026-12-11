# ISPD 年度评分验证

`tools/ispd_score.py` 在新目录运行 Innovus 和当年评分二进制，分别检查退出状态。通过时写入 `score.json`，保留命令、输入及工具哈希、原始报告、评分分项和 Innovus 版本。比较器可用 `load_score` 校验报告与输入哈希并从原始报告重算分项。wire、via 和 DRC 行使用官方表格的 `Values` 原始数值，总分使用报告精度。路由与评分计时独立。

```bash
python tools/ispd_score.py run --run-dir RUN \
  --evaluator ../DetailedRouting/dr-cu/ispd19eval --output-dir RUN/score
```

评分入口核对成功路由的 `result.json`、当前输出哈希和官方输入清单。无 guide 路由的评分仍使用归档的官方 guide。两年都使用原版 Tcl、评分二进制和权重。2019 默认 method A 在 Innovus v23.10-p003_1 中产生缺少 `END DESIGN` 的 DEF 路由覆盖文件。Innovus 报出 `DEFPARS-6002` 和 `IMPDF-2`，评分脚本仍以成功状态退出。坏参考解此时只显示 2 个 DRC。适配器按官方 method B 的完整 DEF 加载方式组合原始 DEF 与候选 `NETS`，保留候选 `VIAS` 以解析路由器生成的 via，支持没有 `SPECIALNETS` 的样本。相同坏参考解随后报告 22 个 DRC。

独立审查在 `build/p0/review-score-rn2UeY/` 复算了 2019 首个 guided 样本的评分。用含 `END DESIGN` 的 method A 覆盖文件和完整 DEF 分别执行，两个评分报告的 SHA-256 都为 `958f5fd4a573ea3f49cf024a1c8ab60235f9890dfd1cadd14ae6a252de86fbb6`，分数均为 1369.85。另一位审查者在第一个 2019 坏参考解的几何报告中数到 10 个 `MAR`，用年度权重 500.0 重算出最大惩罚 5000.00，与报告一致。

## 参考解自检

```bash
python tools/ispd_score.py self-check --year 2018 \
  --evaluators ../DetailedRouting/dr-cu \
  --output-dir build/ispd-score-self-check-18 --timeout 180
python tools/ispd_score.py self-check --year 2019 \
  --evaluators ../DetailedRouting/dr-cu \
  --output-dir build/ispd-score-self-check-19 --timeout 180
```

| Case | Good | Bad |
| --- | ---: | ---: |
| ispd18_sample | 295.73 | 8847.77 |
| ispd18_sample2 | 397.65 | 25066.51 |
| ispd18_sample3 | 43197.78 | 105625.65 |
| ispd19_sample | 1383.72 | 11943.77 |
| ispd19_sample2 | 15505.65 | 39712.51 |
| ispd19_sample3 | 1828295.78 | 1889231.65 |
| ispd19_sample4 | 1580.67 | 55224.27 |

7 对官方参考解均符合 good 分数低于 bad。每对参考解的自检覆盖几何、连通性和分数报告分别缺失或截断的 6 种情况，均被拒绝。各年 `self-check.json` 指向对应 case 目录中的原始报告及失败诊断。另在 `build/p0/score-validator-self-check/verdicts.json` 记录了修改分项、破坏报告哈希以及截断报告后同步修改哈希的拒绝结果。

两年的实际 Innovus 版本均为 `23.10-p003_1`，license checkout 成功。每次执行使用的四个年度工具文件 SHA-256 位于相应的 `commands.json` 和 `score.json`。2018 和 2019 官方评分二进制的 SHA-256 分别为 `3a92cbcc3d015a87502c6181d61c86da3409570e620d62c660a27d8e91994b42` 与 `a13fdc7dec3568528213db49164e5275d38f0c67840fe13455e122c9f65c3118`。

正式评分入口使用 `build/p0/runs/ispd19_sample-guided-1` 的成功路由记录，输出 `build/p0/score-run-validation-19/score.json`，得分 1369.85。将路由状态改为失败、修改记录中的官方 guide 哈希、替换输出 DEF 或替换 staged guide 的四项反例都在 Innovus 启动前被拒绝。原始诊断位于 `build/p0/score-run-negative-checks/`。

当正式评分的四个输入已按路由记录成功暂存和校验、后续步骤失败时，同一目录写入 `score-failure.json`。记录含路由结果、已暂存输入、评分工具和已有原始报告的哈希，以及失败发生的阶段与错误。基线表可以用 `load_failed_score` 复核该记录。成功评分仍以 `score.json` 为准。
