# SHAP交互分析代码介绍

- `prepare_model.py`：准备用于解释分析的已拟合模型、背景样本及测试集输入。
- `compute_shap_interactions.py`：采用KernelSHAP-IQ计算测试样本的两两SHAP交互值。
- `plot_shap_interactions.py`：筛选交互特征对，并绘制SHAP摘要与交互组合图。
