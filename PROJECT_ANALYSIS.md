# Logic Tree DFS 项目分析报告

## 项目概述

这个项目实现了一种叫做 **"逻辑树解码"（Logic Tree Decoding / Logic Branch Decoding）** 的大语言模型（LLM）推理策略。

**核心思想：** 在模型生成文本时，当遇到"不确定性高"的位置（通过熵来衡量），就在这里"分叉"出多条路径继续生成，最终形成一棵"推理树"，而不是传统的单一答案。

**应用场景：** 数学问题（gsm8k）、逻辑推理（reclor）等需要推理的任务。

---

## 一、核心算法模块：logic_tree_decode.py

这是整个项目最核心的文件，实现了逻辑树解码算法。

### 1.1 关键参数

```python
TAU = 0.80          # 熵阈值：当某个位置的熵超过这个值，就分叉
BRANCHES_M = 3      # 每次分叉产生几个分支
MAX_LEAVES = 20     # 最多允许多少个叶子节点（最终答案数量上限）
MAX_NEW_TOKENS = 32768  # 每条路径最多生成多少token
```

### 1.2 核心数据结构

#### Node（节点）
每个节点代表推理树中的一个状态：
```
Node:
  - text: 当前路径生成的文本
  - cum_logprob: 累计对数概率（越大越好）
  - prob: 归一化概率（用于最后加权）
  - length: 已生成的token数量
  - depth: 树的深度（分叉了几次）
  - children: 子节点列表
  - split_positions: 在哪些位置发生了分叉
```

#### PrioritizedItem（优先队列项）
用于深度优先/优先级调度：
```
PrioritizedItem:
  - depth: 深度（越小优先级越高）
  - neg_logprob: 负对数概率（越小=概率越大=优先级越高）
  - node: 对应的节点
  - past: 模型的KV缓存（用于加速推理）
```

### 1.3 核心函数详解

#### 1.3.1 `normalized_entropy_from_logprobs(logprobs)` - 熵计算

**作用：** 计算当前token位置的熵（不确定性度量）

**原理：**
- 熵公式：H = -Σ(p * log(p))
- 熵越大 = 模型越不确定 = 这里可能有多种可能性 = 应该分叉

```
示例：
- 如果模型99%确定下一个词是"the"，熵很低（约0.06）
- 如果模型觉得"但是""然而""所以"都有可能，熵很高（约1.1）
```

#### 1.3.2 `topk_or_nucleus_filter(logits, topk, p)` - 采样过滤

**作用：** 过滤掉概率太低的token，只保留最可能的那些

**原理：** 结合Top-K和Nucleus(Top-P)两种策略
- Top-K：只保留概率最高的K个token
- Nucleus/Top-P：只保留累计概率达到P的最小token集合

```
示例：假设topk=50, p=0.9
词汇表10万个词，但我们只保留：
1. 概率最高的50个词（Top-K）
2. 或者概率加起来达到90%的那些词（Top-P）
取这两个集合的并集
```

#### 1.3.3 `sample_one_from_logits(logits, temperature)` - 带温度采样

**作用：** 根据概率分布采样一个token

**原理：**
- 温度=0：贪婪采样（永远选概率最高的）
- 温度<1：更确定（概率分布更尖锐）
- 温度>1：更随机（概率分布更平坦）

```
公式：p' = softmax(logits / temperature)

示例：原始概率 [0.5, 0.3, 0.2]
- temperature=0.5 → 更尖锐 → 约[0.7, 0.2, 0.1]
- temperature=2.0 → 更平坦 → 约[0.4, 0.35, 0.25]
```

#### 1.3.4 `logic_branch_decode(...)` - 核心算法 ⭐

这是整个项目的灵魂函数。我来详细讲解：

**整体流程图：**
```
     [输入prompt]
          ↓
     [初始化根节点]
          ↓
  ┌──→ [从队列取出优先级最高的节点]
  │         ↓
  │    [模型forward，得到下一个token的概率分布]
  │         ↓
  │    [计算熵 H]
  │         ↓
  │    ┌─ H >= 阈值? ─┐
  │    │              │
  │   [是]          [否]
  │    ↓              ↓
  │ [分叉！]      [正常采样]
  │ [取top-M个token]  [继续生成]
  │ [创建M个子节点]    ↓
  │ [加入队列]    [遇到EOS?]
  │    ↓           ↓
  └────┴───────[否则继续循环]
               ↓
          [遇到EOS：加入叶子列表]
               ↓
          [队列空或叶子满 → 结束]
```

**详细步骤解释：**

**Step 1: 初始化**
```python
root = Node(text="", cum_logprob=0.0, prob=1.0)
frontier = [PrioritizedItem(depth=0, node=root, past=(input_ids, None))]
leaves = []  # 存放最终结果
```

**Step 2: 主循环 - 取出待处理节点**
```python
item = heapq.heappop(frontier)  # 取优先级最高的
# 优先级：先看depth（浅的优先），再看neg_logprob（概率高的优先）
```

**Step 3: 逐token生成**
```python
for _ in range(max_new_tokens):
    # 用模型预测下一个token的概率分布
    out = model(input_ids=cur_ids, past_key_values=cur_past)
    logits = out.logits[:, -1, :]  # 取最后一个位置的logits
```

**Step 4: 计算熵，决定是否分叉**
```python
logprobs = log_softmax(logits)
H_norm = normalized_entropy_from_logprobs(logprobs)
is_split_point = H_norm >= tau  # 熵超过阈值就分叉
```

**Step 5a: 如果分叉**
```python
if is_split_point:
    # 取概率最高的M个token
    top_vals, top_idx = torch.topk(probs, k=branches_m)

    for tid, p in conn_candidates:
        # 创建子节点
        child = Node(
            text = 当前文本 + 新token,
            cum_logprob = 父节点logprob + log(p),
            prob = 父节点prob * (p / 总概率),  # 归一化
            depth = 父节点depth + 1
        )
        # 加入优先队列
        heapq.heappush(frontier, PrioritizedItem(..., node=child))
```

**Step 5b: 如果不分叉**
```python
else:
    # 正常采样一个token
    next_id = sample_one_from_logits(logits, temperature)
    node.text += tokenizer.decode([next_id])
    node.cum_logprob += log(prob)
    node.length += 1

    # 检查是否结束
    if next_id == eos_token:
        leaves.append(node)  # 添加到叶子节点
        break
```

**Step 6: 返回结果**
```python
return root, leaves, new_tokens_cnt
# root: 完整的树结构
# leaves: 所有叶子节点（最终答案）
# new_tokens_cnt: 总共生成了多少token
```

### 1.4 算法本质总结

**一句话：这是一个"在不确定处分叉"的树搜索算法。**

```
传统解码：A → B → C → D → [答案1]

逻辑树解码：
                  ┌→ X → [答案1]
      A → B → ? ─┼→ Y → [答案2]  ← 在"?"处熵很高，分叉
                  └→ Z → [答案3]
```

**优势：**
1. 能探索多种可能性，不会"一条道走到黑"
2. 每个答案都有概率权重，可以做加权投票
3. 可以评估模型的不确定性

---

## 二、阈值计算模块：threshold.py

### 2.1 核心函数 `get_threshold()`

**作用：** 动态计算熵阈值，而不是用固定值

**原理：**
1. 用贪婪解码对少量样本（默认10个）进行推理
2. 收集每个token位置的熵
3. 取第τ百分位数作为阈值（默认τ=80）

```python
def get_threshold(..., tau=80):
    entropies = []  # 收集所有熵值

    for item in data[:10]:  # 10个样本
        for _ in range(max_tokens):
            logits = model(...)  # 推理
            token_entropy = normalized_entropy_from_logprobs(logits)
            entropies.append(token_entropy)

    threshold = np.percentile(entropies, tau)  # 取80%分位数
    return threshold
```

**为什么要动态计算？**
- 不同模型、不同数据集的熵分布不同
- 自适应阈值比固定值更合理

---

## 三、生成模块：generate.py

### 3.1 整体流程

```
[加载模型] → [加载数据集] → [计算阈值] → [逐条推理] → [保存结果]
```

### 3.2 核心逻辑

```python
for item in data:
    # 1. 构建prompt
    prompt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n..."

    # 2. 调用核心算法
    root, leaves, new_tokens_cnt = logic_branch_decode(...)

    # 3. 收集结果
    results.append({
        "complexity": 复杂度（加权深度）,
        "probs": 各叶子的概率,
        "texts": 各叶子的文本,
        "entropies": 各叶子的平均熵,
        ...
    })
```

### 3.3 复杂度指标

```python
complexity = sum(leaf.prob * leaf.depth for leaf in leaves)
```

**含义：** 加权平均深度。分叉越多、深度越深，复杂度越高。

---

## 四、指标计算模块：metrics.py

### 4.1 不确定性指标

#### 加权叶子平均熵 (weighted_leaf_avg_entropy)
```python
uncertainty = Σ(leaf.prob × leaf.entropy)
```
概率加权的平均熵，反映整体不确定性。

#### 最大概率叶子的熵 (max_leaf_avg_entropy)
```python
max_prob_leaf = 找概率最大的叶子
uncertainty = max_prob_leaf.entropy
```

#### 预测熵 (predictive_entropy_weighted)
```python
# 先把答案聚类
answer_buckets = {"9": 0.6, "18": 0.3, "12": 0.1}
# 计算答案级别的熵
pe = -Σ(p × log(p))
```

**区别：**
- 叶子熵：token级别的不确定性
- 预测熵：答案级别的不确定性

### 4.2 准确率标签

#### 加权投票 (answer_vote_weighted)
```python
answer_buckets = {"9": 0.6, "18": 0.3}  # 聚类后概率
final_answer = argmax(answer_buckets)   # 选"9"
label = (final_answer == ground_truth)
```

#### 最小熵选择 (answer_min_entropy)
```python
min_entropy_leaf = 找熵最小的叶子
final_answer = parse_answer(min_entropy_leaf.text)
label = (final_answer == ground_truth)
```

#### Pass@K
```python
passk = any(answer == ground_truth for answer in all_answers)
# 只要有一个答案对了就算对
```

---

## 五、评估模块：evaluate.py

### 5.1 评估指标

#### AUROC (Area Under ROC Curve)
**含义：** 不确定性指标区分对错答案的能力
- AUROC = 1.0：完美区分
- AUROC = 0.5：随机猜测

#### AUARC (Area Under Accuracy-Coverage Curve)
**含义：** 按置信度排序后，覆盖率vs准确率的曲线下面积
- 如果模型置信度可靠，那么"最有信心的答案"应该最准确

#### ECE (Expected Calibration Error)
**含义：** 校准误差，置信度与实际准确率的差距
- ECE = 0：完美校准
- 例如：模型说80%置信，实际上准确率也应该是80%

---

## 六、多样性模块：diversity.py

### 6.1 多样性指标

#### Self-BLEU
```python
# 比较生成的文本之间的相似度
# Self-BLEU越高 = 生成越雷同 = 多样性越低
```

#### 语义距离 (Semantic Distance)
```python
# 用句子嵌入模型编码所有答案
# 计算两两之间的余弦距离
# 距离越大 = 多样性越高
```

#### Diversity指标
```python
# 对嵌入的每个维度计算标准差
# 取几何平均
diversity = exp(mean(log(std_per_dim)))
```

---

## 七、辅助模块

### 7.1 utils.py - 工具函数
- `generate_usr_prompt()`: 根据数据集格式生成用户prompt
- `parse_model_answer()`: 从模型输出中提取答案
- `get_gt_answer()`: 获取标准答案
- `match_answer()`: 判断答案是否匹配

### 7.2 equivalence.py - 答案等价性
- `is_equiv_math()`: 判断两个数学表达式是否等价
- 处理各种数学格式：分数、根号、单位等

---

## 八、整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        项目整体流程                              │
└─────────────────────────────────────────────────────────────────┘

┌──────────────┐    ┌───────────────┐    ┌─────────────────────────┐
│   数据集      │ →  │ threshold.py  │ →  │ 动态计算熵阈值           │
│ (gsm8k等)    │    │               │    │                         │
└──────────────┘    └───────────────┘    └─────────────────────────┘
                                                     │
                                                     ↓
┌──────────────┐    ┌───────────────┐    ┌─────────────────────────┐
│   模型        │ →  │ generate.py   │ →  │ 调用逻辑树解码算法        │
│ (Qwen等)     │    │               │    │ logic_branch_decode()   │
└──────────────┘    └───────────────┘    └─────────────────────────┘
                                                     │
                         ┌───────────────────────────┘
                         ↓
          ┌─────────────────────────────────────┐
          │       logic_tree_decode.py          │
          │                                     │
          │   ┌─────────────────────────────┐   │
          │   │       核心循环               │   │
          │   │                             │   │
          │   │  1. 模型forward             │   │
          │   │  2. 计算熵                  │   │
          │   │  3. 熵高？→ 分叉            │   │
          │   │     熵低？→ 正常采样        │   │
          │   │  4. 直到结束               │   │
          │   │                             │   │
          │   └─────────────────────────────┘   │
          │                                     │
          │   输出：树结构 + 叶子节点列表       │
          └─────────────────────────────────────┘
                         │
                         ↓
          ┌─────────────────────────────────────┐
          │          metrics.py                 │
          │                                     │
          │   计算各种不确定性指标：             │
          │   - 加权熵                         │
          │   - 预测熵                         │
          │   - 复杂度                         │
          │   计算准确率标签：                  │
          │   - 加权投票准确率                  │
          │   - Pass@K                         │
          └─────────────────────────────────────┘
                         │
                         ↓
          ┌─────────────────────────────────────┐
          │         evaluate.py                 │
          │                                     │
          │   计算评估指标：                     │
          │   - AUROC                          │
          │   - AUARC                          │
          │   - ECE                            │
          │                                     │
          │   与baseline对比：                  │
          │   - Greedy解码                     │
          │   - 采样解码(Self-Consistency)      │
          └─────────────────────────────────────┘
                         │
                         ↓
          ┌─────────────────────────────────────┐
          │         diversity.py                │
          │                                     │
          │   计算多样性指标：                   │
          │   - Self-BLEU                      │
          │   - 语义距离                        │
          │   - Diversity                      │
          └─────────────────────────────────────┘
```

---

## 九、核心思想总结

### 9.1 为什么要做这个？

**传统方法的问题：**
1. **贪婪解码**：只选概率最高的，容易陷入局部最优
2. **采样解码**：多次采样成本高，且可能重复

**逻辑树解码的优势：**
1. **有目的地分叉**：只在不确定的地方分叉，效率更高
2. **共享前缀**：相同前缀只计算一次，节省计算
3. **概率归一化**：每个答案有可靠的概率估计

### 9.2 核心公式

**分叉条件：**
```
H(p) >= τ  (熵超过阈值)
```

**叶子概率归一化：**
```
child.prob = parent.prob × (child_p / Σchild_p)
```

**复杂度：**
```
Complexity = Σ(leaf.prob × leaf.depth)
```

**预测熵：**
```
PE = -Σ(answer_prob × log(answer_prob))
```

---

## 十、常见问题

### Q1: 熵阈值怎么选？
- 用`threshold.py`动态计算
- 默认取80%分位数
- 可以通过`--tau`参数调整

### Q2: 分叉数怎么选？
- 默认`BRANCHES_M=3`
- 太少：探索不够
- 太多：计算成本高

### Q3: 最大叶子数怎么选？
- 默认`MAX_LEAVES=20`
- 太少：可能漏掉正确答案
- 太多：计算成本高

### Q4: 这个比采样多次有什么优势？
- 计算效率高（共享前缀）
- 分叉有依据（熵高才分叉）
- 概率估计更可靠

---

*报告完*
