# 来源核对与交接 — Mingyang Final Evaluation

## 你的交付

- `EVALUATION_FINAL.md`：完整评测草稿，包含统一结果表、配对统计、subject 和错误类别分析。
- `evaluation_ieee.tex`：可插入共享 IEEE/Overleaf 主文档的英文章节，不是完整论文。
- `accuracy_paired_intervals.svg`：用现有四组 paired comparison 数据绘制的新图；不代表新增统计实验。
- `data/`：从 Dingwen 分支原样复制的指标、配对统计、subject 数据。
- `reused_figures/`：原样复用的 Figure 6 和 Figure 7（PNG/PDF）；原作者 Dingwen。
- `aggregate_verification.json`：本次汇总一致性与来源文件完整性核对记录。

## 每项结论的来源

所有相对路径以 Dingwen 分支项目根目录为起点。
源版本：Dingwen final-router-analysis 分支的 curated results/router_analysis 目录。

| 内容 / 结论 | 文件 / 位置 | 本次核对范围 |
|---|---|---|
| 500/200/500、seed 42、57 subjects、8–9/3–5/8–9 | data/mmlu_manifest.json；prepare_mmlu.py；MMLU_EVALUATION.md | 核对脚本与 manifest；实际 JSON 行数、subject、归一化 question+choices 重叠、文件 SHA256 |
| Prompt/parser/evaluator 规则 | evaluation.py；routing.py: parse_answer；notebook 的 format_question / generate_answer | 核对实现；正确答案不进入 prompt；无解析答案记错 |
| threshold 0.70、训练/validation/test 职责 | README.md；THRESHOLD_SWEEP.md；router_analysis/README.md | 当前代码与已提交审计说明；未加载原始 joblib |
| 最终实验配置、软件版本与 E2E 边界 | results/final_test_002.md；benchmark.py；BENCHMARK_PROTOCOL.md；router_final_analysis.md 的 Latency variability | 文档与实现交叉核对；没有重新执行 GPU 测量 |
| 输入上下文 | notebook: generate_answer | 每题不同长度；tokenizer 无显式 truncation/max_length；手头汇总未提供 token 范围，不能写成固定 context size |
| 六组 accuracy、latency、P95、throughput、memory、parse rate、overhead | results/router_analysis/data/final_test_metrics.csv；summary_tables.md | CSV 列名、单位、均值/SD/峰值口径；subject 加权准确率对照 |
| Learned 334、Large 333、Small 291；small 41/500 | subject_metrics.csv；final_test_metrics.csv | 分 subject 求和与主表一致 |
| 5.35% observed latency reduction | final_test_metrics.csv | (Large mean − Learned mean) / Large mean；不称 stable/causal speedup |
| p=1、5 wins/4 losses 和配对区间 | paired_accuracy_comparisons.csv；code/analyze_routing.py: paired | 核对表的计数、diff、区间和实现；用二项式求和复算 exact McNemar p；未独立重算 Clopper–Pearson 端点 |
| 保守 paired interval 的方法 | router_final_analysis.md: Statistical Analysis；code/analyze_routing.py: paired | 两个 97.5% exact marginal intervals，再用 Bonferroni 组合；保留 paired sampling 的假设限制 |
| 19 subjects routed small、38 subjects unchanged | subject_metrics.csv；Figure 7 caption | 核对 57 行分布；确认未路由 small 的 subject Learned/Large accuracy 一致 |
| US/World History 和 Logical Fallacies 示例 | subject_metrics.csv；router_final_analysis.md: Subject-Level Analysis | 使用具体分母；每科只有 8 或 9 题，不做显著性/难度断言 |
| 33/41、4 harmful、5 beneficial、4 both-wrong、258 missed savings | routing_breakdown.csv；router_final_analysis.md: Routing Decision Analysis | 2×2 固定模型 outcome 与 learned selection 汇总；不新增逐题案例 |
| 原图 Figure 6、7 与图注 | figures/；figure_captions.md | 原样复制，SHA256 与源图一致；复用作者为 Dingwen |
| 73 项 tests 通过 | provenance/publication_verification.json | 这是分支附带的既有结果；本次未重新运行测试 |
| raw logs / joblib 不在分支中 | RAW_EVALUATION_HANDOFF.md；provenance/team_handoff.json | 本次使用 curated aggregates；没有声称独立审计原始逐题日志 |

## 已完成与尚待整合

已完成：评测方法与数据说明、六组系统表、accuracy/subject/error category 结果文字、统计结果解释、配对区间图、IEEE 章节、出处和贡献说明。

可以请 Sirun 后续复核：E2E 边界、P95 的 pass aggregation、显存口径及性能波动解释。现有指标已足够写表，不影响开工。

W&B：这里只使用分支携带的 snapshot/provenance。原始最终运行记录为 offline。本次没有访问或修改在线 Dashboard，也未确认六组 runs 的实时链接。Dashboard 整理应在取得已授权项目链接后单独完成。

原始 ZIP：目前的章节与表图无需索取。若以后需要新的逐题案例、重算原始日志或独立审计，再使用 RAW_EVALUATION_HANDOFF.md 指定的 team-only 包。

## 论文整合时的写法

- 准确率：66.8% vs 66.6%，5 gains / 4 losses，exact McNemar p=1；不写 significantly better 或 equivalent。
- 性能：observed 5.35% lower mean latency；不写 stable / causal / guaranteed speedup。
- 统计误差线：timing pass SD 不等于 confidence interval；accuracy 的 500 个题目不随 repetitions 或 seeds 增加。
- 对照：test 六组均 both-resident；不要把 standalone validation memory 与 final both-resident memory 作“优化前后”比较。
- Random：validation-fixed p=0.075；test realized small fractions 不完全匹配。
- 贡献：Mingyang 的数据划分、共享评测和最终整理；Dingwen 的统计、routing/subject 分析与原图。勿把复用的工作写成独立新分析。
- 依赖：提交章节片段不会修改主工程依赖。原始图生成环境和 CPU audit 环境不同，参照原分支 README。

