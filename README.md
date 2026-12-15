# 隧道点云标注 V5.0

面向地铁隧道扫描数据的 Windows 桌面工具。打开四列 PTS，沿隧道分段查看点云，在侧视图和横断面上框选、修边，用三维视图检查空间关系，最后按原始点号复核和导出。

**V5.0 新增训练数据增强。** 可以只取审核通过的点，联动预览原始区段和增强结果，批量导出 NPZ、PTS 和标签 CSV。手动标注、七类几何预标、去噪、复核和数据增强都可在 CPU 上运行。只有「智能点选本段」需要另外配置 Point-SAM。

[操作手册](V5/版本说明.md) · [数据增强与样本格式](V5/数据增强.md) · [工程与备份](V5/运行环境.md) · [可选 Point-SAM](V5/point_sam_lab/README.md)

![合成隧道的双图工作台，左侧为侧视图，中间为横断面，右侧为七类候选](docs/workbench.png)

## 安装与启动

验证环境为 Windows x64、Python 3.10.20、Tk 8.6、NumPy 2.2.6、SciPy 1.15.3。请安装带 Tcl/Tk 的 64 位 Python 3.10，在 PowerShell 中执行以下命令。基础功能无需下载模型或初始化子模块。

```powershell
git clone https://github.com/xyjl11/point-sam.git
Set-Location point-sam
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\启动V5标注.cmd
```

如果已激活 Python 3.10 环境，可将 `py -3.10` 换成 `python`。安装后也可以双击根目录的 **启动V5标注.cmd**，按 `Ctrl+O` 打开自己的 PTS。内存紧张时双击 [低内存启动.cmd](V5/低内存启动.cmd)，再将段宽从 `0.4` 调至 `0.2`。

## 没有点云时，先试合成隧道

关闭上一步的窗口，在仓库根目录执行以下命令。[生成脚本](examples/make_demo.py)会创建一段 18 米、862,308 点的虚拟隧道，约占 21 MiB。文件已存在时直接执行第二行即可。

```powershell
.\.venv\Scripts\python.exe .\examples\make_demo.py
.\启动V5标注.cmd .\examples\tunnel.pts
```

1. **定位区段。** 等待全密度点载入，将「起点 s」设为 `0`，段宽设为 `0.4`，点「定位」。示例区段有 22,957 个原始点。
2. **生成候选。** 在「自动预标」中选「本段全宽」，点「七类一起预标」。首次在空工程运行时，右侧应出现七类候选。上图中黄色是待确认的管线。
3. **修边和复核。** 点「三维视图」核对空间位置。用「双图框选」分别在侧视图和横断面画框，按两框交集加点或减点。确认后点「通过并下一项」，或点「存为待审」交给复核员。已通过的点会锁定，需要修改时先在「任务与复核」中退回。
4. **选择输出。** 交付审核结果时使用「发布已审任务」。生成训练数据时按 `Ctrl+G`，选择「当前区段」「仅已通过」「隧道常规」，查看预览后点「导出样本」。保留默认设置时会得到 1 份原样本和 2 份增强副本。

以上截图和点数来自仓库的合成示例，帮助核对操作流程。实际扫描中的遮挡、设备交叉处和算法未检出的区域仍需人工检查。

## 输入与标签

PTS 第一行是点数，之后每行依次为 `X Y Z source_value`，以空白分隔。第四列必须是有符号 32 位整数。以下三行仅展示格式。

```text
2
0.1300 -2.3100 0.4500 77
0.1500 -2.3000 0.4600 80
```

`point_id` 从表头后的第 1 行开始，同坐标的不同点号分别保留。工程与原始文件指纹关联，请保留原始 PTS 和行顺序。沿程 `s` 是文件内坐标，段宽、平移和抖动均使用源坐标单位。

| 类别 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 含义 | 未标 | 管线 | 支架 | 箱柜 | 衬砌 | 轨道 | 轨枕 | 道床 |

## 结果与训练样本

| 入口 | 内容 | 默认位置 |
| --- | --- | --- |
| 保存 `Ctrl+S` | 已确认标签、复核记录与点号附件。黄色候选用 `Ctrl+Shift+S` 暂存 | `V5/projects/annotations/` |
| 快速导出 CSV | 内存中的已确认标签，可能含未保存或未复核的修改 | `V5/exports/` |
| 发布已审任务 | 已通过的点表、类别字典和发布清单 | `V5/exports/已复核/` |
| 数据增强 `Ctrl+G` | 训练 NPZ、样本清单，可另存 PTS 与标签 CSV | `V5/exports/训练样本/` |

![合成断面的原始样本与增强副本，使用同一视角和比例尺](docs/augmentation.png)

NPZ 有四个按点对齐的数组 `xyz`、`point_id`、`intensity` 和 `class_id`。将下方路径换成实际批次目录，即可使用[读取示例](V5/训练示例/读取样本.py)校验文件和统计各类点数。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\V5\训练示例\读取样本.py 'D:\点云训练\某批次' --batch-size 65536
```

**训练时忽略类别 0。** 读取示例将它映射为 `-100`，将类别 1–7 映射为 0–6。先按实际隧道区间划分训练、验证和测试集，再做增强。同一区段及其全部副本应放在同一组。详见[增强指南](V5/数据增强.md)。

## 开发与测试

主程序源码在 [V5/src](V5/src)，附带三组 Windows x64 CPU 加速库和对应 C 源码。无法加载加速库时自动使用 Python 或 NumPy 实现。以下命令从仓库根目录运行。

```powershell
Set-Location .\V5
..\.venv\Scripts\python.exe -X utf8 -B -m src.viewer --help
..\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests
..\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s point_sam_lab -p test_interactive_trial.py
Set-Location ..
```

仓库不包含现场扫描、个人工程、预标缓存、训练输出或模型权重。两项依赖 BLK360 和 RTC360 实测样本的测试在缺少文件时会跳过。智能点选接口测试使用模拟模型，实际推理请按[独立环境说明](V5/point_sam_lab/README.md)配置。

本项目是隧道标注应用。可选的 [Point-SAM 模型源码](https://github.com/zyc00/Point-SAM)由上游项目提供，通过 Git 子模块固定版本。
