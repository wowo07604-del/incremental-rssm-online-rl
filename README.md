# 增量式 RSSM 世界模型与在线强化学习

一维连续控制仿真，随机种子为 7，训练 40 个回合，每回合 50 步。

解压后，在脚本所在目录使用 Python 3.9 或更高版本依次执行以下两条命令。仿真数据由程序在线生成，无需下载外部数据集。

```bash
python3 -m pip install -r requirements.txt
python3 incremental_rssm_online_rl.py
```

运行结束后，程序将结果保存到 results/ 目录。训练回报曲线 fig1_training_return.png 对应图 4，模型预测误差曲线 fig2_model_error.png 对应图 6，位置响应曲线 fig3_position_trajectory.png 对应图 7。

图 5 的数据来自 metrics.json。将初始策略、固定 PD 基线和训练策略的平均回报分别取负，即可得到三种策略的平均累计代价。回报标准差直接采用文件中的对应数值。
