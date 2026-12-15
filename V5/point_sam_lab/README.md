# 可选组件 · Point-SAM 智能点选

主程序的「智能点选本段」会把当前区段或壁带的全密度点写成快照，交给独立 Python 进程推理。模型返回的点只作为候选，由操作者修边、选类和确认。普通标注、七类几何预标及训练样本导出无需执行本页步骤。

## 准备源码和环境

在仓库根目录运行以下 PowerShell 命令。可选子模块固定到 [Point-SAM 25f4fd9](https://github.com/zyc00/Point-SAM/tree/25f4fd9675479f3c951e830771595855ff7ed466)，位于 `V5/point_sam_lab/vendor/Point-SAM`。若使用 GitHub 的 ZIP 下载，请改用 Git 克隆后再初始化子模块。

```powershell
git submodule update --init --depth 1 -- V5/point_sam_lab/vendor/Point-SAM
py -3.10 -m venv .\V5\point_sam_lab\env
$sam = '.\V5\point_sam_lab\env\Scripts\python.exe'
& $sam -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
& $sam -m pip install numpy==2.2.6 timm==1.0.20 safetensors==0.6.2
```

上方命令使用本项目验证过的 CUDA 12.8 版 PyTorch。仅用 CPU 时，将安装地址末尾的 `cu128` 换成 `cpu`，启动前设置 `$env:POINT_SAM_DEVICE = 'cpu'`。CPU 推理建议先取较窄的壁带。适配层使用 PyTorch 实现最远点采样和批量索引，显式点选推理无需编译 torkit3d，也无需安装 Apex。

## 模型文件

从 [Point-SAM 模型页](https://huggingface.co/yuchen0187/Point-SAM) 获取 [ViT-L 权重文件](https://huggingface.co/yuchen0187/Point-SAM/resolve/fb2cd5cd8047e3681491d82fc41b880a9a914fc8/model.safetensors?download=true)，保存到 `V5/point_sam_lab/weights/model.safetensors`。权重约 1.24 GB。程序在首次推理时核对 SHA-256，也可以手动检查。

```powershell
Get-FileHash .\V5\point_sam_lab\weights\model.safetensors -Algorithm SHA256
```

预期摘要为 `bfe0aa4fee2d3c08251271e597954e6a2d26209d003c724d0ff049f578410ab2`。

已有推理环境或权重时，可在同一个 PowerShell 窗口中指定路径后启动。环境变量优先于默认目录。

```powershell
$env:POINT_SAM_PYTHON = 'D:\模型环境\Scripts\python.exe'
$env:POINT_SAM_WEIGHTS = 'D:\模型\model.safetensors'
$env:POINT_SAM_DEVICE = 'auto'
.\启动V5标注.cmd
```

- `POINT_SAM_DEVICE` 支持 `auto`、`cuda:0` 等设备编号和 `cpu`。`auto` 会在可见的 CUDA 设备中优先选择空闲显存较多的一张。
- `POINT_SAM_SHA256` 仅在使用其他兼容权重时设置。使用可信来源给出的 64 位十六进制摘要，校验失败时请先检查文件及其版本。

## 从主程序发起点选

1. 等待全密度点就绪，选择「手动标注」。可先框取壁带，减少邻近目标干扰。
2. 点「智能点选本段」，在模型窗口给目标正提示点，在误选的邻近物体上给负提示点。
3. 点「传回主程序」。确认替换后，在双图中检查候选，按需要修边再提交。模型窗口保留启动时的快照，切换区段后需要重新发起点选。

[推理适配代码](adapter/point_sam_runtime.py)按原始点序处理坐标和特征。模型输入保存在 `snapshots/`，回传文件保存在 `user_trials/returns/`，其中可能含点云和源路径，请按工程数据保管。上游源码和权重的适用条件见各自项目页面。
