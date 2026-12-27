# 基于 RAG 与提示工程的英语四六级备考助手

本项目为浙江树人学院《人工智能及其应用》研究生课程期末大作业。

**学习用工程底座，尚非可直接提交的最终作业。** 课程要求个人独立完成，请本人调整提示策略、扩展知识库、独立标注评测样本，真实运行、分析并按开发进程提交 GitHub。严禁把示例数据或未运行结果当成实际结果。

## 一、运行环境

- Windows / macOS / Linux；Python 3.10+（推荐 Python 3.11）。
- 不需要安装 Flask、PyTorch、向量数据库等 Python 第三方依赖。
- 本地 Ollama。进入终端执行 `ollama list` 查看已安装模型。
- 默认 `qwen2.5:1.5b` 是轻量化建议，不代表已经安装；若已有其他模型，页面和评测命令改成真实模型名。若没有模型且有足够磁盘与网络，可执行 `ollama pull qwen2.5:1.5b`。

## 二、启动（PyCharm）

1. 解压，PyCharm → File → Open → 选择包含 `app.py` 的文件夹。
2. 选择本机 Python 3.11 解释器，无需新装依赖。
3. 启动 Ollama 应用，Terminal 执行 `ollama list`；若不能连接，另开终端执行 `ollama serve` 并保持运行（若已运行不要再开）。
4. 在 PyCharm 中运行 `app.py`，或终端输入 `python app.py`。Windows 可双击 `start.bat`（前提是 python 位于 PATH）。
5. 浏览器打开 http://127.0.0.1:8000 ，输入 `ollama list` 给出的模型名称。

## 三、三个模块与技术

|模块|示例|技术|
|--|--|--|
|词汇解析|affect 和 effect 有何区别？|RAG + 任务提示|
|语法诊断|She go to school every day.|RAG + 纠错提示|
|写作反馈|输入一小段自己写的作文|RAG + 分维度提示|

检索使用自建 JSON 知识条目，通过英文词和中文字符/二元组分词、TF-IDF 加权余弦相似度排名，返回最多 3 条依据；提示工程将任务模板及检索内容拼入模型请求。采用轻量词法检索，并非原始 RAG 论文里的神经检索架构。页面显示实际检索条目与模型结果。切换到“直接模型（对照）”后不会提供检索上下文。

## 四、本人必须完成的开发工作

- [ ] `data/task_prompts.json`：亲自修改至少两个任务的提示，补充自己设计的输出格式或 few-shot 示例。记录修改前后效果。
- [ ] `data/knowledge.json`：检查 12 条 AI 示例知识，改写、补充至少 8 条自己的学习笔记，编号唯一，注明是自建资料；不要抄录未授权的真题。
- [ ] `data/evaluation_seed.json`：人工核验示例，另存 `data/evaluation.json` 并独立新增至少 8 条，使总数 ≥20，覆盖 normal、boundary、failure。标注 `expected_source`（无对应知识则 null）及关键答案 `terms`，不要简单把知识原文复制为问题。
- [ ] 增强一个机制，例如学习历史导出、知识条目编辑、检索阈值过滤；依据自己的使用经验实现并测试。这是本人有意义的代码贡献。
- [ ] 实际运行全部评测，人工审核回答语义正确性与错误；评测表保留真实输出。不要将关键词覆盖率称为模型准确率。

## 五、评测和消融

命令示例（模型名按真实环境替换）：

```powershell
python -m unittest discover -s tests -v
python evaluate.py --model qwen2.5:1.5b --data data/evaluation.json
```

第一次可用 `python evaluate.py --data data/evaluation_seed.json` 调试。只有补齐样本后的真实运行才可进入正式报告。脚本对每条样本分别执行有 RAG 与无 RAG，温度均为 0，模型及任务提示规则固定，以隔离检索上下文的影响。

输出 `results/details.csv`：每一条真实模型回复、耗时、检索 ID、Token 和错误；`results/summary.json`：汇总；`results/comparison.svg`：结果图。生成失败不会被记成成功。若调用异常，先检查模型与服务。

指标：

- 服务成功率 = 返回非空模型结果的次数 / 调用次数（不是任务正确率）。
- 关键词覆盖率 = 回答中出现的期望关键词数 / 标注关键词数，再按有效回复取均值（自动代理指标，不能当作准确率）。
- 检索命中率 = Top-3 检索结果包含标注条目 ID 的样本数 / 有标注来源的有效 RAG 样本数；无 RAG 或无来源标注不计。
- 平均响应时长 = 有效请求用时均值（秒）；Token 数取 Ollama 返回字段（如缺失标记为空）。

再人工审核实际回答正确性：按是否满足预定语义要点逐题标 0/1（或明确可复算规则），统计语义正确/任务完成比例。截取至少两条真实的失败输出并归类分析。

## 六、仓库目录

```
app.py                    Web 服务
core.py                   检索、提示拼接、Ollama 接口
web/index.html             浏览器界面
data/knowledge.json        自建知识库示例
data/task_prompts.json     任务模板（本人迭代）
data/evaluation_seed.json  评测标注示例（本人扩展）
evaluate.py                消融评测与输出脚本
tests/test_core.py         离线测试
requirements.txt          依赖说明
start.bat                 Windows 一键启动
报告撰写与答辩指南.md      模板填写步骤（不是已完成报告）
```

## 七、GitHub 真实开发提交建议

先用自己的账号创建公开仓库，按实际开发顺序提交。例：

1. `init: set up local Web learning tasks and model client`（工程底座）；
2. `feat: extend vocabulary knowledge and improve task prompts`（自己改动 prompts 和知识库）；
3. `test: add independent test cases and reproduce RAG ablation`（本人标注、真实结果与文档）。

实际提交时不要把 API Key、个人资料或虚假结果提交到仓库。仓库公开可访问，报告封面、附录 A、学习通链接须一致。报告 AI 声明里如实说明 ChatGPT/Codex 参与方案与工程骨架生成，并具体记录本人修改与核验。

## 实际模型配置与实验结果

本项目实际使用 Ollama 本地模型
qwen3.5:0.8b-course，主模型参数量为
752.39M，量化方式为 Q8_0。

### 启动命令

在 PowerShell 中执行：

$env:OLLAMA_MODEL="qwen3.5:0.8b-course"
python app.py

浏览器访问 http://127.0.0.1:8000。

### 实验结果

|实验配置|关键词覆盖率|服务成功率|
|--|--:|--:|
|优化前无RAG|80.00%|100%|
|优化前有RAG|90.00%|100%|
|优化后无RAG|86.67%|100%|
|优化后有RAG|95.00%|100%|

### 实验文件说明

- results：12条样本预实验结果。
- results_final：20条样本正式消融实验结果。
- results_optimized：优化后同一评测集复测结果。
- failure_cases.py：典型失败案例验证脚本。

优化前后实验使用同一评测集，关键词覆盖率
不等同于人工语义准确率。不同模型版本及
运行环境可能导致实验结果存在差异。

项目采用AI辅助开发，并通过本地真实运行、
失败案例分析及提示词与知识库修改进行验证。
