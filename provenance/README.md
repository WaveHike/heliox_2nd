# 科研实验溯源

在项目根目录使用 `python -m provenance`。Linux、Python 3.8+，通用层仅使用标准库。使用实验原有的解释器，ASR 接入层还需要该模型原有的 Benchmark 依赖。每次 run 创建 `输出根目录/result_version/execution_id/`。终端依次打印执行目录和验证结果。

## 启动、验证、恢复

以下命令可以直接在本工程运行。两个示例分别计算输入均值、迭代产生带父资产 ID 的多个状态文件。

```bash
cd /media/xlt/203A28373A280C7A/heliox_2nd
python -m provenance run provenance/examples/reduce.json /tmp/heliox-executions
python -m provenance run provenance/examples/iterate.json /tmp/heliox-executions
```

对本次交付的实际示例，可以执行以下检查。restore 的目的目录必须尚未存在。

```bash
execution=$(head -n 1 provenance/evidence/iterate.txt)
python -m provenance verify "$execution"
(cd "$execution" && sha256sum -c provenance/artifact_hashes.sha256)
restore_parent=$(mktemp -d)
python -m provenance restore "$execution" "$restore_parent/source"
python -m provenance diff "$execution" "$(head -n 1 provenance/evidence/reduce.txt)"
```

verify 从压缩包重算逐文件及整体摘要，复核实际执行目录、Python 进程证据、资产及派生关系，再校验结果文件集合。restore 先核对封存摘要并完整读取压缩包，只恢复普通文件到新目录。diff 输出逐文件的新增、删除和修改摘要。外部数据、权重、解释器及本机依赖需要单独提供。

## 定义一个实验

复制 examples/reduce.json 并修改。root 相对于描述文件，sources 是相对于 root 的明确文件名或 glob，每个表达式必须命中文件。entry 是快照内的入口，args 为参数数组。配置放入 config，自定义元数据可放入 metadata。入口可通过 `PROVENANCE_EXECUTION/provenance/spec.json` 读取生效配置，通过 `PROVENANCE_OUTPUT` 定位产物目录。种子和决定性计算选项在 config 中声明，由业务程序实际应用。已有 Benchmark 的实际种子和设备设置来自 runner 的 resolved_config.yaml。

```json
{
  "root": ".",
  "entry": "analysis.py",
  "sources": ["analysis.py", "settings/*.json", "shared/**/*.py"],
  "dependencies": {"calibration/filter.py": "/absolute/local/filter.py"},
  "experiment_type": "acoustic_analysis",
  "result_version": "pilot_v1",
  "config": {"seed": 7},
  "metadata": {"operator_note": "development data"},
  "assets": [
    {"asset_type": "feature_manifest", "role": "input", "location": "/absolute/data/manifest.json", "version": "v1"}
  ]
}
```

dependencies 将显式声明的外部本地文件映射为快照内相对路径。程序应导入该路径。配置引用的其他配置、动态导入的包、启动脚本须一并列入 sources 或 dependencies，包括被 Git 忽略的文件。已知不能归档的依赖写入 dependency_gaps 字符串列表，验收将显示 unverified。大型二进制文件使用 assets。源码捕获接受常见 Python、Shell 和配置文本，单文件上限 16 MiB，拒绝软链接路径、目录穿越、同名不同源和敏感文件特征。依赖声明应具体，避免通配整个项目。

入口为 Shell 文件时设置 `"shell": true`。启动器固定使用 /bin/bash，Python 子进程继承快照引导环境。通用 Shell 或原生进程树的源码覆盖状态保留 unverified。可在可信 Python 项目中使用 subprocess 或 multiprocessing 的 spawn 方式。绕过 site 初始化、移动模块路径或未重定向的 editable 本地依赖会影响验收。覆盖检查针对正常科研程序，不提供操作系统沙箱、恶意程序防篡改或完整系统调用审计。

## 资产、事件及谱系

在业务程序中调用下面的接口。类型和 metadata 可自行定义，每次 asset 返回新的 asset_id。已知摘要可传 expected_sha256。文件验证采用流式 SHA-256，目录或 URI 可通过逐文件清单引用。单独登记清单文件只证明清单字节，底层数据需要逐文件登记或由对应读取程序校验。登记为引用的内容在报告中显示 unverified。登记时间使用 UTC，历史资产的原始生成时间可以另存至 metadata。

```python
import os
from pathlib import Path
from provenance.runtime import asset, event

out = Path(os.environ["PROVENANCE_OUTPUT"])
data_id = asset("measurements", "input", "/data/features.json", version="v1")
model_id = asset("initial_weights", "input", "/models/initial.bin")
# 在这里运行科研程序并将结果写到 out。
asset("derived_features", "output", out / "features.bin",
      parents=[data_id, model_id], config={"normalization": "v1"})
event("evaluation", split="development", metrics={"example_metric": 0.25})
```

输入、输出、中间及外部引用分别使用 input、output、intermediate、external。events.jsonl 和 assets.jsonl 使用文件锁追加。lineage.json 归集父执行、输入与产物、资产间的边。新实验如果消费旧 checkpoint，在新 spec 中设置 parent_archive（父执行绝对目录）、parent_execution_id 及 parent_asset_ids，并登记 checkpoint 路径及预期 SHA。新产物 parents 可引用这些父资产。只提供父 ID 而无法核对来源时，验证保留未核验状态。派生实验获得新的 execution_id。

## 执行身份与恢复

同一描述重复 run 会获得新目录和 execution_id。通用 experiment_id 由实验描述及扩展源码摘要计算。Benchmark 采用 runner 原有 manifest、配置、环境和 legacy 源码摘要组成的 experiment_id，完成后归入 execution.json。执行目录名使用随机 UUID，目录锁串行化恢复请求。状态、PID、UTC 起止、时区、单调时长和每次尝试的命令记录在 execution.json。Python 进程起止及模块来源在 processes/ 下。

对中断或失败的执行使用 `python -m provenance resume /absolute/execution`。启动器校验原快照、已恢复源码及已有封存记录，复用 execution_id，保留 attempts 与独立日志。入口通过 PROVENANCE_RESUME=1 获知恢复请求，业务程序负责读取检查点、识别已完成步骤及防止输出混写。Benchmark 复用已有 runner 恢复协议。硬终止可能遗留 running 状态和无 end 的进程记录，后续读取会显示缺口。进程存活检测适用于同一主机。若捕获本身不完整，需要修复声明并创建新执行。

## 接入 Benchmark

```bash
CUDA_VISIBLE_DEVICES='' /home/xlt/anaconda3/envs/SEWATER/bin/python -m provenance run \
  provenance/examples/benchmark_fixture.json /tmp/heliox-executions
```

以上为 3 条合成音频的 CPU 工程夹具。正式版本可以用模型原环境生成描述，参数依次为工程目录、model_id、新版本、已处理数据绝对目录、5 个实际预热 WAV。下面的占位路径需替换。benchmark-spec 仅读取注册表和路径并输出 JSON。

```bash
python -m provenance benchmark-spec ASR_initial_assessment whisper_base fp16_future_v1 \
  /absolute/processed_data /absolute/warm1.wav /absolute/warm2.wav /absolute/warm3.wav \
  /absolute/warm4.wav /absolute/warm5.wav > /tmp/new_asr_spec.json
```

经项目批准开展未来正式实验时，在该模型注册的 Python 环境执行 `python -m provenance run /tmp/new_asr_spec.json /absolute/new_executions`。入口在快照中调用原 run_experiment，显式传入外部数据根目录。冻结清单、sidecar、metrics 配置和 registry 随源码归档。具有 source_path 的模型将已声明的源码映射为 local_model_code，映射后的真实配置由 runner 保存；变更配置路径会进入其配置指纹。使用的权重、暖机数据和数据清单作为资产登记，数据目录中的 WAV/TXT 仍由原有加载器按冻结清单验证。三轮 worker 继承同一 cwd 与快照模块路径。快照构建、文件摘要、模块清单落盘和独立复核位于 worker 测量区间之外。Python 解释器级监测本身可能带来少量开销，真实 GPU 开销尚未量化。

## 如何解读验收

execution.json 的 completed 表示命令成功退出，provenance_verification.json 单独给出归档验收。CLI 的退出码 0、1、2 分别表示通过、失败、存在未核验项。结果、失败原因及已收集证据保留在执行目录。独立 verify 会按调用时仍可访问的文件重新检查。封存校验清单可独立保管，用于识别记录被整体替换。校验清单自身、可重算的验证报告及运行锁不递归纳入清单。源码执行目录通过快照中的逐文件摘要单独比对。

Git 信息对工作区只读，差异内容仅限快照文件路径。未跟踪和忽略文件的执行字节直接来自文件系统。environment.json 记录解释器、系统、当前环境的 Python 包版本、可读取的安装来源、Conda 构建和已知校验值。可恢复性还取决于原始外部资产、包和驱动是否能再次取得。标准库和安装库按解释器路径识别，此版本未归档第三方库的全部字节。子进程环境采用允许列表，配置、命令、日志、源码必须适合科研归档。内置凭据名、URL 和内容特征检查只能识别常见形式。程序应避免打印或写入任何密钥。所有运行记录位于本地。

具体测试证据及适用边界见 [工程验收记录](ACCEPTANCE.md)。
