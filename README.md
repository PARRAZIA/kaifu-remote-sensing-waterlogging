# 开福区遥感影像场景预测与城市内涝敏感区分析

课程设计的源代码提交版本。代码保持实验程序原样，报告使用“场景预测”表述，软件菜单中的原名称保留。

## 功能与文件

- `rsapp/app.py`：PySide6桌面界面、工作流与模型调用。
- `rsapp/core.py`、`pretrained.py`：场景分类推理、公开模型适配与水体分割。
- `rsapp/linear.py`、`spectral.py`：方案04道路候选、光谱指数与线状结构处理。
- `rsapp/waterlogging.py`、`waterlogging_ui.py`：地形指标、双路径敏感区筛选、分级管控和成果浏览。
- `rsapp/train*.py`：本地模型训练。训练评价与开福区区域调用分开说明。
- `tests/`：工程原有功能检查脚本。
- `docs/`：使用手册、模型来源及场景预测术语对应说明。
- `test_data.zip`：真实影像及已有实验成果组成的教学测试包，解压后保留目录层级。

## 部署和启动

Windows 64位，Python 3.12。源码安装方式：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m rsapp.app
```

已有完整便携程序的使用者保留 `.runtime`、`.venv`、`models`、`demo`、`data/boundaries` 与 `rsapp` 的相对位置，双击 `启动程序.bat`。仅下载本仓库的源代码不能替代便携运行环境和模型权重。

## 模型与测试数据

公开ResNet18来源：<https://huggingface.co/cm93/resnet18-eurosat>；六波段水体UNet++来源：见 `docs/公开模型来源.md`。代码按 `models/resnet18_eurosat`、`models/pretrained_s2`、`models/classifier`、`models/segmenter.ts` 读取对应文件。

本地训练权重与完整便携环境在课程提交材料中单独保存，未将大型运行环境和权重混入源码仓库。数据来源、分辨率、裁剪方式见测试包内 `数据说明.md`。内涝模块可手动选择测试包中的DEM、场景预测栅格、水体掩膜、类别表和边界，无需沿用开发电脑路径。

## 实验链条

预处理 → 场景预测、水体分割、道路方案比较 → 选定方案04 → DEM地形与水体邻近性筛选 → 居住和工业场景专项分析及道路叠加 → 统计、专题图与核查清单。

当前内涝模块分析静态空间敏感性，输出分级核查对象与管控建议。模型训练指标对应各自测试集，源码检查脚本不替代区域精度评价。

数据与模型的来源及许可见配套文档；本仓库未另行变更第三方资源的许可。
