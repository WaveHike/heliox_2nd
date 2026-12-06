# 通用 Provenance 工程验收记录

2026-12-06，验收范围为单机 Linux、可信实验程序、显式声明源码及输入资产。P0 与 P1 已实现并通过下列 CPU 范围验收。可从项目根目录运行 README 中的三个示例。正式 CUDA 环境接入尚待未来实验验证。

## 工程差异

实施前已核对 ASR_initial_assessment/summary_report 下的 Source_Provenance_Plan.md、Git_Source_Fingerprint_Final_Review.md、Data_Audit.md，以及 benchmark/runner.py、result_io.py、dataset.py、timing.py、gpu_monitor.py、config/metrics.py。现有 runner 自行生成配置、环境及实验指纹，锁定结果目录，读取完整轮次并通过 spawn 串行启动独立进程。现有 run_experiment 已支持注入输入数据根目录及输出根目录，因此此次通过独立 bridge 接入，Benchmark 核心的代码差异为零。工作区原有 registry 和报告脚本修改不属于本次交付。

| 新增实现 | 责任 |
|---|---|
| storage.py、independent.py | 按声明捕获单份文件字节，记录来源及角色，防止路径越界，独立进程验证后恢复 |
| git_info.py、environment.py | 只读记录 Git、限定 diff 路径、登记环境和可用软件包信息 |
| __main__.py、sitecustomize.py、observe.py | 版本目录、执行锁、身份及 attempts、快照入口和解释器进程证据 |
| runtime.py、verify.py | 资产、事件及派生关系，归档和运行证据验收 |
| benchmark_bridge.py | 从原文件提取原有指纹函数，复用 run_experiment 的配置、身份、三轮运行及恢复 |
| examples、tests | 两类独立 CPU 实验、Benchmark 接入夹具、负向与恢复测试 |

[实现及测试代码补丁](evidence/implementation.patch)为本次新增代码相对空文件的统一差异。归档示例保存了其运行时公共模块的实际字节。

## 实际执行结果

| 验收项目 | 实际结果 | 证据 |
|---|---|---|
| 公共模块专项测试 | 14 通过。涵盖 Git 状态、忽略源码、默认 JSON 分隔符、捕获竞态、外部依赖、路径安全、恢复及隔离、缺失或修改的资产、谱系错误和进程来源异常 | [完整日志](evidence/unit.txt) |
| 现有 Benchmark CPU 回归 | 67 通过，1 项真实 CUDA/NVML 测试跳过。测试模块为 dataset、metrics、gpu、runner、result_layout | [完整日志](evidence/benchmark_cpu.txt) |
| 均值计算 | 从快照加载数据，登记输入和输出，执行及归档验证通过 | [实际执行目录与结果](evidence/reduce.txt) |
| 迭代运算 | 登记两项输入、逐步状态和运行事件，资产派生关系及结果验证通过 | [实际执行目录与结果](evidence/iterate.txt) |
| Benchmark 接入 | 3 条合成样本，独立三轮，worker PID 分别为 60、79、98，全部从同一恢复目录加载 benchmark.runner。CPU 夹具按原协议报告 memory_unavailable，溯源验收通过 | [执行结果](evidence/benchmark_acceptance.txt) |
| 独立复核 | 三个执行均在另一解释器进程通过 verify 及 sha256sum；恢复至新空目录后逐文件核对 SHA，文件数分别为 14、14、38 | [进程时间、来源和恢复记录](evidence/independent.txt) |
| 第一阶段冻结文件 | 既有冻结清单的 33 项 SHA-256 均通过 | [校验记录](evidence/phase1_integrity.txt) |

CPU Benchmark 快照的 legacy 指纹为 `d30ba39475a4aab899d386abb5a944135cd97e7c05d49ada196e303e39a49680`。扩展指纹另见实际执行目录的 source_manifest.json。三个 worker 的真实起止时间来自各自解释器的 UTC 记录。各轮业务身份通过原有 run_summary 与 worker_state 对应到 PID。

捕获竞态测试在一次重复执行中暴露了时间戳粒度不足的问题。最终实现同时检查大小、文件元数据及复读摘要，快照清单和 tar 使用同一份已捕获字节。修订后 14 项专项测试通过。

## 测试命令

```bash
cd /media/xlt/203A28373A280C7A/heliox_2nd
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s provenance/tests -v
cd ASR_initial_assessment
env -u BENCHMARK_TEST_GPU_UUID CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /home/xlt/anaconda3/envs/SEWATER/bin/python -m pytest -p no:cacheprovider -q \
  tests/test_{dataset,metrics,gpu,runner,result_layout}.py
```

Git 状态夹具仅在临时仓库产生本地测试提交、暂存差异及 detached HEAD。项目仓库只读。最初尝试的 sensevoice_gpu 解释器缺少 pytest，正式 CPU 回归使用已有 SEWATER 环境。

## 验收边界

- **实验成功与证据完整分别判断。** Shell 可执行，无法完整核实其原生子进程时为 unverified。从原项目目录动态执行未归档的 Python 文件会使溯源失败，业务输出仍保留。可移植交付以 tar 及相对路径清单为准，当前运行证据中的模块和外部资产位置按原执行主机绝对路径验证。
- **环境恢复。** 已记录解释器、包、可得安装来源和构建信息。缺少包缓存、私有仓库或外部资产时只能按记录重建条件，不能保证跨硬件逐位复现。显式配置和输入应当完整描述业务所需环境。挂载路径、驱动和机器设置需独立准备。
- **可信程序及本机访问权限。** 校验侧重可复算性和意外变更检测。封存清单没有数字签名，应独立保管。Python 观测基于正常解释器启动、审计事件和退出回调。原生库内部任意代码执行、恶意绕过监测、所有嵌套子进程及动态生成内存代码超出证明范围。操作人员需要审核归档源码、配置、命令和业务日志是否含敏感信息。
- **未验证。** 真实 GPU 运行、各模型的动态三方后端、断电、跨主机恢复、真实子模块仓库和大规模并发未做现场验收。当前基于显式依赖映射的正式 Benchmark 接口需要在各自注册环境和可访问资产下运行。
- **扩展范围。** 新研究方法可自行登记模型、配置、指标、checkpoint、随机数或其他状态文件。具体算法如何生成并恢复这些状态由业务入口实现。分布式调度、软件包镜像、训练框架专用恢复均属于 P2。
