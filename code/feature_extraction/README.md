# 特征提取代码介绍

- `access_features.py`：提取源码中的访问控制相关度量和源码结构特征。
- `source_syntax.py`：提取源码语法结构、函数和行级度量。
- `feature_core.py`：提供源码解析、ABI统计、字节码反汇编及操作码统计工具。
- `behavior_features.py`：聚合部署后七天窗口内的交易、内部调用、事件日志及执行轨迹信息。
- `feature_vector.py`：统一调用源码、ABI、字节码和链上记录特征提取函数，并合并特征。
