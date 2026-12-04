将网页 `tools/define_motor` 导出的真实标定 TXT 复制到这里，命名为
`motor_offsets.txt`，或修改 `configs/xz2_him.conf` 的 `calibration` 路径。

必须是版本 2，包含 ID 0–11 的全部方向与偏置，XML 角度均已填写，反馈来源均为
`frozen`。不提供可误用于实机的全零偏置样例；`--mock` 在内存中使用单位映射。

坐标关系为 `q_xml = sign * q_motor + offset`。
更换电机安装、编码器参考发生变化后，应重新确认标定是否有效。
