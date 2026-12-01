# RAS 投稿前扫描楼层三组评分比较

正式协议以 [PROTOCOL.json](PROTOCOL.json) 和 [正式冻结文件](FORMAL_FREEZE.json) 为准。实验开始于北京时间 2026 年 12 月 1 日 12:03:17，硬截止为 12 月 3 日 12:03:17。主评价使用第 96 个付费动作完成后的重建与占据观测，动作预算为 192。扫描网格用于生成仿真传感数据，并作为评价参考。表面 F1 采用 5 cm 容差，自由空间覆盖率使用每个起点预先冻结的可达自由格作为分母。

| 组 | 全局候选评分 |
| --- | --- |
| A | 去程覆盖 |
| B | 去程覆盖 + Schmid 等的 TSDF 重建收益移植 |
| C | 去程覆盖 + NSO 已测表面重观测收益 |

三组共用区域及原生候选资格、候选生成、相同目标下的局部 S 选路、传感、融合、动作计费、返航和执行规则。全局评分只含表中指定的收益，继承平分规则和原生规划分支的非正收益处理。门口、新区域、剩余前沿、重复目标、路程以及物体开口的旧全局附加项不进入此次比较。TSDF 移植的论文、代码版本及与原实现的差异见 [TSDF_BASELINE.md](TSDF_BASELINE.md)。

## 执行器与冻结前核验

用归档传感包和仿真几何重放 9 次已记录碰撞。4 次是扫描外缘缺少地面支撑，2 次是同一 Replica 边的高差约 30.27 mm，3 次是同一 HM3D 边的亚平方毫米投影残差超过数值容差。车体高度带内无障碍物相交。完整的替代在线扫掠检查拦下 32 条已执行动作中的 30 条，正式三组保留同一原执行器和仿真器。详见 [碰撞诊断](validation/COLLISION_DIAGNOSIS.json) 和 [执行器冻结决定](validation/COLLISIONS.json)。

开发场景的 [同状态评分审计](validation/SAME_STATE.json) 复现旧输入轨迹，并使用同一候选池核对新三种评分。旧扫描场景的 [闭环接线检查](validation/scanned_smoke_receipt.json) 核对实际派发使用对应评分。这两项用于程序验证。

## 可核查结果

四个楼层来自 Matterport3D、Replica 和 Gibson 三处物理场所。Replica 上下层共属同一栋住宅。执行在北京时间 12 月 1 日 14:24:03 关闭了全部 24 轮，无调度层待完成任务。

- [楼层、起点、初始传感包和选取规则](holdout_scenes/FORMAL_SCENE_MANIFEST.json)
- [可核查结果说明](results/formal/RESULT_NOTE_ZH.md) · [逐轮终止与第 96 步指标](results/formal/episodes.csv)
- [逐起点配对](results/formal/paired_by_start.csv) · [逐楼层配对](results/formal/paired_by_floor.csv) · [中文结果说明](results/formal/RESULTS_ZH.md)
- [正式运行台账](execution/formal/phase_receipt.json) · [归档数据索引](ARCHIVE_INDEX.json)

