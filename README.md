# ESC-MCTS

基于蒙特卡洛树搜索（MCTS）的情感支持对话规划系统。

## 项目简介

ESC-MCTS 将 MCTS 算法应用于情感支持对话（Emotional Support Conversation）的策略规划。系统通过 LLM 模拟支持者（Supporter）与求助者（Seeker）之间的多轮对话，由 MCTS 引导支持者在每一轮选择最优的对话行为（Dialog Act），从而提升对话质量。

## 系统架构

```
ESC-MCTS/
├── core/
│   ├── game.py          # 对话游戏框架（DialogGame / EmotionalSupportGame）
│   ├── mcts.py          # MCTS 算法实现（标准 / 开环 / 并行）
│   ├── players.py       # 对话角色模型（Supporter / Seeker / Planner）
│   ├── gen_models.py    # 生成模型接口（OpenAI / 本地模型）
│   └── helpers.py       # 对话会话管理（DialogSession）
├── utils/
│   ├── prompt_examples.py   # Few-shot 示例对话
│   ├── two_shot_examples.py # 双样本示例
│   └── utils.py             # 工具函数
├── data/
│   └── ESConv.json      # 情感支持对话数据集
└── interactive.py       # 交互式运行入口
```

## 核心组件

### 对话游戏框架 (`core/game.py`)

- `DialogGame`：抽象基类，定义回合制对话系统接口
- `EmotionalSupportGame`：情感支持对话的具体实现
  - **系统对话行为（8种）**：Question、Restatement、Reflection of Feelings、Self-disclosure、Affirmation and Reassurance、Provide Suggestions、Information、Others
  - **用户情绪状态（6种）**：distressed、anxious、neutral、relieved、grateful、closure
  - **终止条件**：用户达到 `closure` 状态为成功；超过最大轮数（默认8轮）或持续 distressed 为失败

### MCTS 算法 (`core/mcts.py`)

| 类 | 说明 |
|---|---|
| `MCTS` | 标准闭环 MCTS，确定性状态转移 |
| `OpenLoopMCTS` | 开环 MCTS，用对话行为序列作为状态键，支持多重实现（realization）采样 |
| `OpenLoopMCTSParallel` | 并行版本，批量生成下一状态的实现 |

**开环 MCTS 的核心思想**：LLM 输出具有随机性，同一策略序列可能产生不同的具体话语。开环 MCTS 将状态抽象为对话行为序列（如 `Question__Affirmation__Question`），并为每个抽象状态维护多个具体话语样本（realizations），从而在搜索时对 LLM 输出的分布进行建模。

UCT 公式：

```
U(s,a) = Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
```

### 角色模型 (`core/players.py`)

- `EmotionalSupportSystemPlanner`：调用 LLM 预测下一步对话行为的概率分布及对话价值估计
- `SupporterModel` / `SupporterChatModel`：根据对话行为生成支持者话语
- `SeekerModel` / `SeekerChatModel`：模拟求助者的回应

### 生成模型 (`core/gen_models.py`)

- `OpenAIModel`：OpenAI Completion API（code-davinci-002、text-davinci-003）
- `OpenAIChatModel`：OpenAI Chat API（gpt-3.5-turbo）
- `LocalModel`：HuggingFace Transformers 本地模型

## 快速开始

### 环境配置

```bash
export OPENAI_API_KEY="your-api-key"
```

### 交互模式（MCTS 规划）

```bash
python interactive.py \
  --algo MCTS_ESC \
  --llm gpt-3.5-turbo-0125 \
  --num_mcts_sims 10 \
  --max_realizations 2
```

### 原始提示模式（无 MCTS）

```bash
python interactive.py --algo raw-prompt --llm gpt-3.5-turbo-0125
```

## 参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--algo` | `MCTS_ESC` | 规划算法：`MCTS_ESC` 或 `raw-prompt` |
| `--llm` | `gpt-3.5-turbo-0125` | 使用的语言模型 |
| `--num_mcts_sims` | `10` | 每轮 MCTS 模拟次数 |
| `--max_realizations` | `2` | 每个状态最大话语样本数 |
| `--Q_0` | `0.25` | 未探索状态的初始 Q 值（控制探索程度） |
| `--cpuct` | `1.0` | UCT 探索系数（越大越倾向探索） |
| `--log` | `WARNING` | 日志级别（10=DEBUG, 20=INFO, 30=WARNING） |

## 对话流程

```
用户输入
   ↓
预测用户情绪状态（Dialog Act）
   ↓
OpenLoopMCTS 搜索（num_mcts_sims 次模拟）
   ↓
选择最优对话行为（argmax of visit counts）
   ↓
从 realizations 中选取价值最高的话语输出
   ↓
Supporter 回复
```

## 扩展开发

**添加新对话行为**：修改 `EmotionalSupportGame.get_game_ontology()` 及 `players.py` 中的 Planner 提示词。

**实现新游戏**：继承 `DialogGame`，实现 `get_dialog_ended()`（终止逻辑）和 `get_game_ontology()`（本体定义）。

**调整 MCTS 行为**：修改 `cpuct`（探索系数）和 `Q_0`（初始乐观值）。Few-shot 示例位于 `utils/prompt_examples.py`，对模型行为影响显著。
