# RAS 投稿前扫描场景仿真

按登记清单运行 4/4 个此前未参与开发的扫描楼层，共 24 个方法与起点组合。共有 7/24 轮保留了第 96 个付费动作完成时的有效观测。每个转向、平移和返程动作均按冻结共用规则计费。

A 为去程覆盖，B 在 A 上叠加公开方法的 TSDF 重建收益移植，C 在 A 上叠加本文已测表面重观测收益。三种评分共用候选生成、传感器、地图融合、底层动作规则和返程规则。

## 逐起点运行

| 楼层 | 起点 | 策略 | 第 96 步表面 F1 | 第 96 步自由空间覆盖 | 终止动作数（末次动作） | 返回原始位姿 | 模拟碰撞数 | 终止／缺失原因 |
|---|---|---|---:|---:|---:|---|---:|---|
| mp3d_habitat_example | 1 | A | 73.65% | 71.12% | 104（forward） | 否 | 1 | collision |
| mp3d_habitat_example | 1 | B | 73.65% | 71.12% | 106（forward） | 否 | 1 | collision |
| mp3d_habitat_example | 1 | C | 73.65% | 71.12% | 104（forward） | 否 | 1 | collision |
| mp3d_habitat_example | 2 | A | 16.79% | 29.97% | 192（left） | 是 | 0 | sensor_terminal |
| mp3d_habitat_example | 2 | B | 16.79% | 29.97% | 192（left） | 是 | 0 | sensor_terminal |
| mp3d_habitat_example | 2 | C | 16.79% | 29.97% | 192（left） | 是 | 0 | sensor_terminal |
| replica_apartment0_lower | 1 | A | 缺失 | 缺失 | 8（forward） | 否 | 1 | collision / native_stop_before_96:collision |
| replica_apartment0_lower | 1 | B | 缺失 | 缺失 | 8（forward） | 否 | 1 | collision / native_stop_before_96:collision |
| replica_apartment0_lower | 1 | C | 缺失 | 缺失 | 8（forward） | 否 | 1 | collision / native_stop_before_96:collision |
| replica_apartment0_lower | 2 | A | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |
| replica_apartment0_lower | 2 | B | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |
| replica_apartment0_lower | 2 | C | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |
| replica_apartment0_upper | 1 | A | 缺失 | 缺失 | 50（forward） | 否 | 1 | collision / native_stop_before_96:collision |
| replica_apartment0_upper | 1 | B | 缺失 | 缺失 | 60（forward） | 否 | 1 | collision / native_stop_before_96:collision |
| replica_apartment0_upper | 1 | C | 缺失 | 缺失 | 50（forward） | 否 | 1 | collision / native_stop_before_96:collision |
| replica_apartment0_upper | 2 | A | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |
| replica_apartment0_upper | 2 | B | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |
| replica_apartment0_upper | 2 | C | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |
| gibson_rs | 1 | A | 缺失 | 缺失 | 86（left） | 是 | 0 | no_positive_option_at_anchor / native_stop_before_96:no_positive_option_at_anchor |
| gibson_rs | 1 | B | 缺失 | 缺失 | 27（forward） | 否 | 1 | collision / native_stop_before_96:collision |
| gibson_rs | 1 | C | 84.64% | 96.23% | 192（forward） | 是 | 0 | sensor_terminal |
| gibson_rs | 2 | A | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |
| gibson_rs | 2 | B | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |
| gibson_rs | 2 | C | 缺失 | 缺失 | 0 | 未离开起点格 | 0 | current_footprint_not_known_safe / native_stop_before_96:current_footprint_not_known_safe |

## 逐楼层配对差

每个对照只使用同起点、两种策略均有合格第 96 步观测的配对。楼层内对可用起点等权，跨楼均值对可计算楼层等权。分母保留所有登记起点。

| 楼层 | 对照 | 有效起点 / 登记 | F1 差值 | 自由空间覆盖率差值 |
|---|---|---:|---:|---:|
| mp3d_habitat_example | C-B | 2/2 | +0.00 pp | +0.00 pp |
| mp3d_habitat_example | B-A | 2/2 | +0.00 pp | +0.00 pp |
| mp3d_habitat_example | C-A | 2/2 | +0.00 pp | +0.00 pp |
| replica_apartment0_lower | C-B | 0/2 | 缺失 | 缺失 |
| replica_apartment0_lower | B-A | 0/2 | 缺失 | 缺失 |
| replica_apartment0_lower | C-A | 0/2 | 缺失 | 缺失 |
| replica_apartment0_upper | C-B | 0/2 | 缺失 | 缺失 |
| replica_apartment0_upper | B-A | 0/2 | 缺失 | 缺失 |
| replica_apartment0_upper | C-A | 0/2 | 缺失 | 缺失 |
| gibson_rs | C-B | 0/2 | 缺失 | 缺失 |
| gibson_rs | B-A | 0/2 | 缺失 | 缺失 |
| gibson_rs | C-A | 0/2 | 缺失 | 缺失 |
| 等权楼均值（1/4 个楼层） | C-B | 2/8 | +0.00 pp | +0.00 pp |
| 等权楼均值（1/4 个楼层） | B-A | 2/8 | +0.00 pp | +0.00 pp |
| 等权楼均值（1/4 个楼层） | C-A | 2/8 | +0.00 pp | +0.00 pp |

每行运行记录和观测哈希见 [episodes.csv](episodes.csv)。各起点的对应原值见 [paired_by_start.csv](paired_by_start.csv)，楼层均值和配对分母见 [paired_by_floor.csv](paired_by_floor.csv)。表面 F1 使用 5 cm 距离阈值。覆盖率为独立参考掩膜内正确观测为空闲的格点比例。
