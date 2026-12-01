# RAS 小论文 TARE 随机种子核验结果包

本实验沿用 2026 年 11 月 24 日与 TARE 比较时登记的四个仿真楼层和原起点。新增种子只控制 TARE 原生视点采样器。场景种子、RGB-D／二维激光、室内配置、位姿输入、占据图执行器、深度融合、计费和返航规则均继承原实验。每轮最多 192 个计费动作，主要评价时点为完成第 96 步。四层统一使用种子 20261201–20261205。原始四轮 TARE 的种子没有记录，其单次结果单列保留。对照 NSO 为原来每层一轮的 `combined_S`。

TARE 采用 Cao 等在 RSS 2021 发布的实现，原生版本为 `44500592b86138257273e0cab264e6a847ccefc7`。实验比较的是共同传感条件和执行规则下的规划结果。原适配保留 TARE 的室内内部感知模型，每 5 帧点云触发关键位姿，关闭远端航点外推。种子补丁为原采样分布提供每轮可复核的随机数来源，墙钟计时器仍按原模式工作。 [原论文](https://doi.org/10.15607/RSS.2021.XVII.018) · [精确上游版本](https://github.com/caochao39/tare_planner/tree/44500592b86138257273e0cab264e6a847ccefc7)

## 给 Windows 论文窗口

解压结果包后打开 `PAPER_RESULTS_EN.md`。从逐运行、逐楼和配对 CSV 引用数值。第 96 步缺测与返航失败有单独原因，空字段应保留为缺失。CSV 中 C、P、R、F1 和 J 为 0–1 小数，带 `pp` 的差值字段以百分点计。原始四个单次 TARE 结果和新增固定种子的运行在表中标有来源。

[本次协议及楼层登记](PROTOCOL.json) · [执行冻结及代码哈希](EXECUTION_FREEZE.json) · [原生样本验证](validation/SAMPLER_QUALIFICATION.json) · [原四楼比较](https://github.com/Jimmy7338/NSO/blob/0d80f2371c95d677d6bd24ea4827aefec1b1d403/experiments/offline_20261124_tare_four_floor/RESULTS.md)

## 指标口径

覆盖率 C 使用固定的可达自由格掩膜。表面 P、R、F1 使用全场景参考表面和 5 cm 距离阈值，联合质量 J 为 C 与 F1 的乘积。正式返航需要车辆离开起点后回到登记的原始位置和朝向。返航指标使用该实际终止时刻，返航动作数可能因方法与种子而异。第 96 步按固定动作数配对，早停的终点值不代替第 96 步。A95 为覆盖率第一次达到 95% 的动作数。

## 文件

Windows 使用 `results/corrected/` 下的表。初版汇总的同名列覆盖了返航状态，复核版从原始轨迹重新确认返航。两版的第 96 步、终点和返航测量以及配对表逐项一致。 [纠正记录](validation/evaluator_correction.json) · [完整核验](validation/final_evaluator_verification.json)

- [英文论文结果段](PAPER_RESULTS_EN.md) · [结果及差值说明](results/corrected/RESULTS.md)
- [逐运行记录](results/corrected/episodes.csv) · [第 96 步、返航和实际终点指标](results/corrected/checkpoints.csv) · [逐轮配对](results/corrected/pairs.csv)
- [每楼的均值、样本标准差和范围](results/corrected/floor_summary.csv) · [按相同种子统计的四楼汇总](results/corrected/seed_blocks.csv) · [失败与未达阈值](results/corrected/failures.csv)
- [正式台账](execution/formal/phase_receipt.json) · [原始日志 SHA256 索引](logs/RUN_LOG_INDEX.json) · [冻结前的构建记录](native/BUILD_RECEIPT.json)
- [历史反馈及 Matterport3D 候选评分审计](audits/ARCHIVAL_AUDITS.md) · [本次 TARE 宿主反馈审计](audits/REPEAT_HOST_FEEDBACK.json)

原运行的几何参考、逐帧传感核验、运动和大文件都保存在小车中控研究工作区。日志索引给出每个文件的中控绝对路径、哈希和包内相对路径（若有）。Windows 论文窗口可直接读取结果及证明，无需 Linux 的 ROS 运行环境。
