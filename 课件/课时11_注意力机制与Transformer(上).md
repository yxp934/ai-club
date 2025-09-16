# 第11课时：注意力机制与Transformer（上）

## 课程信息
- **时长**: 120分钟
- **难度**: ⭐⭐⭐
- **前置知识**: 神经网络基础、RNN基础概念
- **适合对象**: 高中生AI社团成员

## 课程目标
完成本课程后，学生将能够：
- 理解注意力机制的核心思想和直觉含义
- 掌握Self-Attention的基本原理和计算过程
- 了解Multi-Head Attention的基本概念
- 理解Transformer的基础架构
- 了解位置编码的作用
- 能够使用现有工具进行简单的注意力机制实验
- 理解AI技术从RNN到Transformer的发展历程

## 时间分配（120分钟）

| 时间段 | 内容 | 教学方式 |
|--------|------|----------|
| 0-20分钟 | 从RNN到Transformer：AI的重大突破 | 讲解 + 互动 |
| 20-40分钟 | 注意力机制的直观理解 | 理论讲解 + 示例 |
| 40-60分钟 | Self-Attention实际操作 | 代码演示 + 体验 |
| 60-70分钟 | **休息时间** | - |
| 70-95分钟 | Multi-Head Attention基础原理 | 讲解 + 可视化 |
| 95-110分钟 | Transformer结构介绍与位置编码 | 理论 + 示意图 |
| 110-120分钟 | 课堂总结与作业布置 | 总结 + 作业 |

---

## 第一部分：从RNN到Transformer的技术演进（15分钟）

### 1.1 传统序列建模的挑战

#### RNN/LSTM的局限性

```python
# 传统RNN的三大问题
"""
🔄 问题1: 串行处理 - 无法并行计算
  必须一个一个处理词语，效率低

📉 问题2: 长距离依赖问题
  最后一个词很难"记住"第一个词的信息

📊 问题3: 信息瓶颈
  所有信息必须压缩在一个小向量中
"""

# 简化的RNN处理过程
class SimpleRNN:
    def process_sentence(self, words):
        """ 比如：["我", "爱", "学习", "AI"] """
        hidden_state = None  # 初始状态
        
        for word in words:  # 一个一个处理
            hidden_state = self.process_word(word, hidden_state)
        
        return hidden_state  # 最终的一个向量包含所有信息
```

#### 早期注意力机制的启发

```python
# Bahdanau Attention (2014) - 第一个注意力机制
"""
核心思想：不再只依赖最后的隐藏状态，
而是让解码器"关注"所有编码器状态

这启发了后来的Self-Attention：
如果编码器-解码器之间可以有注意力，
为什么编码器内部不能有注意力？
"""

def bahdanau_attention(decoder_hidden, encoder_states):
    # 计算每个编码器状态的重要性
    scores = []
    for h_enc in encoder_states:
        score = attention_score(decoder_hidden, h_enc)
        scores.append(score)
    
    # 加权平均
    weights = softmax(scores)
    context = weighted_sum(encoder_states, weights)
    return context
```

### 1.2 Transformer的革命性突破

```python
# Transformer的四大突破
"""
🚀 1. 并行处理：所有词同时计算
🎯 2. 直接联系：任意两个词可以直接“交流”
📊 3. 信息丰富：每个词都保持完整信息
🧠 4. 注意力机制：关注重要信息
"""

# 直观对比：RNN vs Transformer
class ProcessingComparison:
    def rnn_way(self):
        """
        RNN方式：串行处理
        词1 -> 隐藏状态1
        词2 + 隐藏状态1 -> 隐藏状态2
        词3 + 隐藏状态2 -> 隐藏状态3
        """
        pass
    
    def transformer_way(self):
        """
        Transformer方式：并行处理
        所有词同时计算注意力矩阵
        每个词都能“看到”其他所有词
        """
        pass
```

---

## 第二部分：注意力机制的数学原理和直觉理解（20分钟）

### 2.1 注意力机制的核心直觉

#### 人类注意力的启发

```python
# 从人类注意力理解AI注意力
"""
📝 例子：阅读“这只猫很可爱”

人类怎么做？
1️⃣ 看到所有词：“这”、“只”、“猫”、“很”、“可爱”  
2️⃣ 问题：“什么很可爱？”
3️⃣ 注意力分配：
   - “猫” → 非常重要 (90%)
   - “可爱” → 很重要 (80%)
   - 其他词 → 不太重要 (10%)
4️⃣ 结论：“猫”是可爱的

AI注意力和人类一样！
"""
```

#### 数学抽象

```python
# 注意力机制的简单原理
"""
🔍 三个重要概念：
Query (Q) = “我想找什么”
Key (K) = “我是什么”  
Value (V) = “我的实际内容”

🎯 目标：找到最相关的信息，给它更高的权重

📊 数学公式（看起来复杂，其实很简单）：
Attention(Q,K,V) = softmax(QK^T)V

🗣️ 翻译成人话：
1. Q和K比较相似度 → 得分
2. 得分转成百分比 → 注意力权重
3. 按权重对V加权平均 → 最终结果
"""

import torch
import torch.nn.functional as F

def attention_intuition_demo():
    # 模拟句子："The cat sat on the mat"
    words = ["The", "cat", "sat", "on", "the", "mat"]
    
    # 简化的词嵌入（实际应该是高维向量）
    word_embeddings = {
        "The": [1, 0, 0],
        "cat": [0, 1, 0], 
        "sat": [0, 0, 1],
        "on": [1, 1, 0],
        "the": [1, 0, 0],
        "mat": [0, 1, 1]
    }
    
    # 当Query是"cat"时，它会关注哪些词？
    query = word_embeddings["cat"]  # [0, 1, 0]
    
    attention_scores = []
    for word in words:
        key = word_embeddings[word]
        # 简单的点积相似度
        score = sum(q*k for q,k in zip(query, key))
        attention_scores.append(score)
    
    # 归一化得到注意力权重
    weights = F.softmax(torch.tensor(attention_scores, dtype=torch.float), dim=0)
    
    print("Query: cat")
    print("Attention weights:")
    for word, weight in zip(words, weights):
        print(f"  {word}: {weight:.3f}")
```

### 2.2 Scaled Dot-Product Attention 详解

#### 数学推导

```python
def scaled_dot_product_attention_explained():
    """
    详细解释 Scaled Dot-Product Attention 的每一步
    """
    
    # 步骤1：为什么需要缩放？
    """
    QK^T 的结果可能会很大，导致softmax饱和
    
    假设 Q,K 的元素都是从均值0，方差1的分布采样
    那么 QK^T 的方差约为 d_k（维度）
    当 d_k 很大时，QK^T 的值域会很大
    
    例如：d_k=64时，QK^T可能在[-50, 50]范围内
    softmax(50) ≈ 1, softmax(-50) ≈ 0
    梯度几乎为0，无法学习
    
    解决方案：除以sqrt(d_k)进行缩放
    """
    
    d_k = 64
    Q = torch.randn(10, d_k)  # [seq_len, d_k]
    K = torch.randn(10, d_k)
    
    # 未缩放的注意力分数
    scores_unscaled = torch.matmul(Q, K.transpose(-1, -2))
    print(f"未缩放分数的标准差: {scores_unscaled.std():.3f}")
    
    # 缩放后的注意力分数
    scores_scaled = scores_unscaled / torch.sqrt(torch.tensor(d_k, dtype=torch.float))
    print(f"缩放后分数的标准差: {scores_scaled.std():.3f}")
    
    return scores_scaled

def attention_visualization():
    """
    可视化注意力权重矩阵
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 模拟一个简单的注意力权重矩阵
    sentence_len = 8
    np.random.seed(42)
    
    # 创建有意义的注意力模式
    attention_weights = np.zeros((sentence_len, sentence_len))
    
    # 对角线附近的注意力（局部依赖）
    for i in range(sentence_len):
        for j in range(sentence_len):
            distance = abs(i - j)
            attention_weights[i, j] = np.exp(-distance/2) + np.random.normal(0, 0.1)
    
    # 添加一些长距离依赖
    attention_weights[2, 6] = 1.5  # 特殊的长距离注意力
    attention_weights[1, 7] = 1.2
    
    # 归一化为注意力权重
    for i in range(sentence_len):
        attention_weights[i] = F.softmax(torch.tensor(attention_weights[i]), dim=0).numpy()
    
    # 绘制热力图
    plt.figure(figsize=(10, 8))
    im = plt.imshow(attention_weights, cmap='Blues', aspect='auto')
    
    # 添加数值标注
    for i in range(sentence_len):
        for j in range(sentence_len):
            plt.text(j, i, f'{attention_weights[i,j]:.2f}', 
                    ha='center', va='center', fontsize=8)
    
    plt.colorbar(im)
    plt.xlabel('Key Positions')
    plt.ylabel('Query Positions') 
    plt.title('Attention Weight Matrix Visualization')
    
    # 添加词汇标签（示例）
    words = ['The', 'cat', 'that', 'was', 'sitting', 'on', 'the', 'mat']
    plt.xticks(range(sentence_len), words, rotation=45)
    plt.yticks(range(sentence_len), words)
    
    plt.tight_layout()
    plt.show()
```

---

## 第三部分：Self-Attention详细实现（30分钟）

### 3.1 从零开始实现Self-Attention

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SimpleAttention:
    """
    简化版Self-Attention，高中生可以理解的版本
    """
    
    def __init__(self, d_model=64):  # 使用更小的维度
        self.d_model = d_model
        
        # 三个简单的变换矩阵
        self.W_q = nn.Linear(d_model, d_model, bias=False)  # “问题”生成器
        self.W_k = nn.Linear(d_model, d_model, bias=False)  # “答案”索引生成器
        self.W_v = nn.Linear(d_model, d_model, bias=False)  # “内容”生成器
    
    def forward_simple(self, x):
        """
        简单的Self-Attention计算过程
        
        输入：x 表示一句话的所有词向量
        输出：每个词的新表示（融合了上下文信息）
        """
        print(f"📝 输入句子形状: {x.shape}")  # [批次, 句子长度, 词向量维度]
        
        # 步骤1：生成Q、K、V
        Q = self.W_q(x)  # “我想找什么”
        K = self.W_k(x)  # “我是什么”  
        V = self.W_v(x)  # “我的实际内容”
        print(f"✨ 生成Q、K、V，形状都是: {Q.shape}")
        
        # 步骤2：计算相似度得分
        scores = torch.matmul(Q, K.transpose(-2, -1))  # Q 和 K 的点积
        scores = scores / math.sqrt(self.d_model)  # 缩放，避免数值太大
        print(f"📊 相似度得分形状: {scores.shape}")
        
        # 步骤3：转换成注意力权重
        attention_weights = F.softmax(scores, dim=-1)  # 转成概率分布
        print(f"⚖️ 注意力权重形状: {attention_weights.shape}")
        
        # 步骤4：加权求和
        output = torch.matmul(attention_weights, V)
        print(f"🎆 输出形状: {output.shape}")
        
        return output, attention_weights
    
    def step2_compute_scores(self, Q, K):
        """
        步骤2: 计算注意力分数
        
        Q @ K^T 计算所有位置对之间的相似度
        """
        print("步骤2: 计算注意力分数")
        
        scores = torch.matmul(Q, K.transpose(-2, -1))
        print(f"原始分数形状: {scores.shape}")  # [batch, seq_len, seq_len]
        print(f"分数数值范围: [{scores.min():.3f}, {scores.max():.3f}]")
        
        # 缩放
        d_k = Q.size(-1)
        scaled_scores = scores / math.sqrt(d_k)
        print(f"缩放后数值范围: [{scaled_scores.min():.3f}, {scaled_scores.max():.3f}]")
        print()
        
        return scaled_scores
    
    def step3_apply_mask(self, scores, mask=None):
        """
        步骤3: 应用掩码（可选）
        
        掩码用途：
        - Padding mask: 忽略填充位置
        - Causal mask: 防止看到未来信息（用于解码器）
        """
        print("步骤3: 应用掩码")
        
        if mask is not None:
            print(f"掩码形状: {mask.shape}")
            # 将掩码位置设为负无穷，softmax后变为0
            scores = scores.masked_fill(mask == 0, -1e9)
            print("已应用掩码")
        else:
            print("无掩码")
        print()
        
        return scores
    
    def step4_softmax_normalization(self, scores):
        """
        步骤4: Softmax归一化
        
        将分数转换为概率分布：每行和为1
        """
        print("步骤4: Softmax归一化")
        
        attention_weights = F.softmax(scores, dim=-1)
        print(f"注意力权重形状: {attention_weights.shape}")
        print(f"每行的和: {attention_weights.sum(dim=-1)[0, 0]:.6f}")  # 应该接近1
        print()
        
        return attention_weights
    
    def step5_weighted_sum(self, attention_weights, V):
        """
        步骤5: 加权求和
        
        使用注意力权重对值向量V进行加权平均
        """
        print("步骤5: 加权求和")
        
        output = torch.matmul(attention_weights, V)
        print(f"输出形状: {output.shape}")  # 与输入x相同
        print()
        
        return output
    
    def forward_with_explanation(self, x, mask=None):
        """
        完整的前向传播，带详细解释
        """
        print("=" * 50)
        print("Self-Attention 逐步执行")
        print("=" * 50)
        
        # 步骤1: 线性变换
        Q, K, V = self.step1_linear_transformations(x)
        
        # 步骤2: 计算分数
        scores = self.step2_compute_scores(Q, K)
        
        # 步骤3: 应用掩码
        scores = self.step3_apply_mask(scores, mask)
        
        # 步骤4: Softmax归一化
        attention_weights = self.step4_softmax_normalization(scores)
        
        # 步骤5: 加权求和
        output = self.step5_weighted_sum(attention_weights, V)
        
        print("Self-Attention 执行完成！")
        print("=" * 50)
        
        return output, attention_weights

# 演示使用
def demo_self_attention():
    """
    演示Self-Attention的工作过程
    """
    # 设置参数
    batch_size = 2
    seq_len = 5
    d_model = 8
    
    # 创建示例输入
    x = torch.randn(batch_size, seq_len, d_model)
    print(f"输入序列形状: {x.shape}")
    print(f"表示: {batch_size}个序列，每个长度{seq_len}，嵌入维度{d_model}")
    print()
    
    # 初始化Self-Attention
    self_attn = SelfAttentionStep(d_model)
    
    # 执行前向传播
    output, weights = self_attn.forward_with_explanation(x)
    
    # 分析结果
    print("结果分析:")
    print(f"输出与输入形状相同: {output.shape == x.shape}")
    print(f"注意力权重矩阵对称性: 不一定对称，因为Q和K使用不同的变换")
    
    return output, weights
```

### 3.2 Self-Attention的几何理解

```python
def geometric_interpretation():
    """
    Self-Attention的几何解释
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    # 在2D空间中可视化注意力机制
    def visualize_attention_2d():
        # 创建示例词向量（2D，便于可视化）
        words = ["我", "爱", "深度", "学习"]
        embeddings = torch.tensor([
            [1.0, 2.0],   # 我
            [2.0, 1.0],   # 爱  
            [3.0, 3.0],   # 深度
            [4.0, 2.5]    # 学习
        ])
        
        # 简化的注意力权重（手动设计，突出模式）
        attention_matrix = torch.tensor([
            [0.1, 0.6, 0.2, 0.1],  # "我" 主要关注 "爱"
            [0.5, 0.2, 0.1, 0.2],  # "爱" 主要关注 "我"
            [0.1, 0.1, 0.3, 0.5],  # "深度" 主要关注 "学习"
            [0.1, 0.1, 0.7, 0.1]   # "学习" 主要关注 "深度"
        ])
        
        plt.figure(figsize=(12, 5))
        
        # 子图1: 原始词向量空间
        plt.subplot(1, 2, 1)
        for i, (word, emb) in enumerate(zip(words, embeddings)):
            plt.scatter(emb[0], emb[1], s=100, label=word)
            plt.annotate(word, (emb[0], emb[1]), xytext=(5, 5), 
                        textcoords='offset points', fontsize=12)
        
        plt.xlabel('维度 1')
        plt.ylabel('维度 2')
        plt.title('原始词向量空间')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 子图2: 注意力权重可视化
        plt.subplot(1, 2, 2)
        im = plt.imshow(attention_matrix, cmap='Blues', aspect='auto')
        plt.colorbar(im)
        
        # 添加数值
        for i in range(len(words)):
            for j in range(len(words)):
                plt.text(j, i, f'{attention_matrix[i,j]:.1f}', 
                        ha='center', va='center', fontweight='bold')
        
        plt.xticks(range(len(words)), words)
        plt.yticks(range(len(words)), words)
        plt.xlabel('Key (被关注的词)')
        plt.ylabel('Query (查询的词)')
        plt.title('注意力权重矩阵')
        
        plt.tight_layout()
        plt.show()
        
        # 计算上下文化的表示
        contextualized = torch.matmul(attention_matrix, embeddings)
        
        print("上下文化后的表示:")
        for i, (word, orig, ctx) in enumerate(zip(words, embeddings, contextualized)):
            print(f"{word}: {orig.tolist()} -> {ctx.tolist()}")
        
        return contextualized

    return visualize_attention_2d()
```

---

## 第四部分：Multi-Head Attention架构深度解析（25分钟）

### 4.1 为什么需要多头注意力？

```python
class SimpleMultiHeadAttention:
    """
    简化版多头注意力：好比多个人同时阅读一篇文章
    """
    
    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # 所有头的Q、K、V变换可以并行计算
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        
        # 输出投影
        self.W_o = nn.Linear(d_model, d_model, bias=False)
    
    def why_multiple_heads(self):
        """
        为什么需要多个注意力头？
        """
        print("🤔 为什么要多个头？")
        print()
        
        print("👥 想象一个情景：")
        print("   • 1个人阅读：只能发现一种模式")
        print("   • 8个人同时阅读：可以发现多种模式")
        print()
        
        print("🔍 不同的关注点：")
        print("   • 头1：关注语法关系（主谓宾）")
        print("   • 头2：关注情感色彩")
        print("   • 头3：关注时间关系")
        print("   • 头4-8：发现其他隐藏模式")
        print()
        
        print("🚀 好处：更全面的理解能力！")
        print()
    
    def demonstrate_head_specialization(self):
        """
        演示不同注意力头的专业化
        """
        # 模拟8个头的注意力模式
        seq_len = 6
        num_heads = 8
        
        # 创建不同的注意力模式
        attention_patterns = torch.zeros(num_heads, seq_len, seq_len)
        
        # Head 1: 局部注意力（关注相邻词）
        for i in range(seq_len):
            for j in range(max(0, i-1), min(seq_len, i+2)):
                attention_patterns[0, i, j] = 1.0
        attention_patterns[0] = F.softmax(attention_patterns[0], dim=-1)
        
        # Head 2: 全局注意力（关注所有位置）
        attention_patterns[1] = torch.ones(seq_len, seq_len) / seq_len
        
        # Head 3: 头部注意力（关注句首）
        attention_patterns[2, :, 0] = 0.8
        attention_patterns[2, :, 1:] = 0.2 / (seq_len - 1)
        
        # Head 4: 尾部注意力（关注句尾）
        attention_patterns[3, :, -1] = 0.8
        attention_patterns[3, :, :-1] = 0.2 / (seq_len - 1)
        
        # Head 5-8: 随机模式（实际训练中会学出有意义的模式）
        for h in range(4, num_heads):
            attention_patterns[h] = F.softmax(torch.randn(seq_len, seq_len), dim=-1)
        
        # 可视化不同头的注意力模式
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        axes = axes.flatten()
        
        head_names = [
            "局部注意力", "全局注意力", "头部注意力", "尾部注意力",
            "模式5", "模式6", "模式7", "模式8"
        ]
        
        for h in range(num_heads):
            im = axes[h].imshow(attention_patterns[h], cmap='Blues', aspect='auto')
            axes[h].set_title(f'Head {h+1}: {head_names[h]}', fontsize=10)
            axes[h].set_xlabel('Key')
            axes[h].set_ylabel('Query')
            plt.colorbar(im, ax=axes[h])
        
        plt.tight_layout()
        plt.show()
        
        return attention_patterns
    
    def forward_detailed(self, x):
        """
        详细的前向传播过程
        """
        batch_size, seq_len, d_model = x.size()
        
        print(f"输入形状: {x.shape}")
        print(f"模型维度: {self.d_model}, 头数: {self.num_heads}, 每头维度: {self.d_k}")
        print()
        
        # 步骤1: 线性变换得到Q、K、V
        Q = self.W_q(x)  # [batch, seq_len, d_model]
        K = self.W_k(x)
        V = self.W_v(x)
        
        print(f"Q/K/V 形状: {Q.shape}")
        
        # 步骤2: 重塑为多头格式
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k)
        
        print(f"重塑后 Q 形状: {Q.shape}")
        
        # 步骤3: 转置以便批量计算
        Q = Q.transpose(1, 2)  # [batch, num_heads, seq_len, d_k]
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        print(f"转置后 Q 形状: {Q.shape}")
        
        # 步骤4: 计算缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attention_weights = F.softmax(scores, dim=-1)
        
        print(f"注意力权重形状: {attention_weights.shape}")
        
        # 步骤5: 应用注意力权重
        attended = torch.matmul(attention_weights, V)
        
        print(f"注意力输出形状: {attended.shape}")
        
        # 步骤6: 拼接多头输出
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(batch_size, seq_len, self.d_model)
        
        print(f"拼接后形状: {attended.shape}")
        
        # 步骤7: 最终线性投影
        output = self.W_o(attended)
        
        print(f"最终输出形状: {output.shape}")
        print()
        
        return output, attention_weights

# 演示多头注意力
def demo_multihead_attention():
    """
    演示多头注意力的完整过程
    """
    batch_size = 1
    seq_len = 6
    d_model = 8
    num_heads = 4
    
    # 创建输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 初始化多头注意力
    multihead = MultiHeadAttentionExplained(d_model, num_heads)
    
    # 解释动机
    multihead.explain_motivation()
    
    # 演示头的专业化
    print("演示不同注意力头的专业化模式:")
    multihead.demonstrate_head_specialization()
    
    # 详细前向传播
    print("\n" + "="*50)
    print("多头注意力前向传播详解")
    print("="*50)
    
    output, weights = multihead.forward_detailed(x)
    
    return output, weights
```

### 4.2 Multi-Head Attention的数学机制

```python
def mathematical_analysis():
    """
    多头注意力的数学分析
    """
    
    print("数学分析：多头注意力的线性代数视角")
    print("="*50)
    
    d_model = 512
    num_heads = 8
    d_k = d_model // num_heads  # 64
    
    print(f"模型维度: {d_model}")
    print(f"头数: {num_heads}")
    print(f"每头维度: {d_k}")
    print()
    
    # 分析参数量
    print("参数量分析:")
    
    # 单头注意力的参数量
    single_head_params = 3 * d_model * d_k  # W_q, W_k, W_v
    print(f"单头注意力参数量: {single_head_params:,}")
    
    # 多头注意力的参数量
    multihead_params = 3 * d_model * d_model + d_model * d_model  # Q,K,V + 输出投影
    print(f"多头注意力参数量: {multihead_params:,}")
    
    # 实际上是相同的计算复杂度！
    print(f"参数量比例: {multihead_params / single_head_params:.1f}x")
    print()
    
    # 计算复杂度分析
    print("计算复杂度分析:")
    seq_len = 1024
    
    # 注意力矩阵计算复杂度
    attention_flops = seq_len * seq_len * d_k * num_heads
    print(f"注意力计算 FLOPs: {attention_flops:,}")
    
    # 与全连接层对比
    ffn_flops = seq_len * d_model * (4 * d_model)  # 通常FFN的隐层是4倍
    print(f"FFN 计算 FLOPs: {ffn_flops:,}")
    print(f"注意力/FFN 计算比例: {attention_flops/ffn_flops:.2f}")
    print()
    
    # 内存复杂度
    print("内存复杂度分析:")
    attention_memory = seq_len * seq_len * num_heads * 4  # float32
    print(f"注意力权重内存: {attention_memory:,} bytes = {attention_memory/1024/1024:.1f} MB")
    
    # 对于长序列的影响
    for length in [512, 1024, 2048, 4096]:
        mem = length * length * num_heads * 4 / 1024 / 1024
        print(f"序列长度 {length}: {mem:.1f} MB")

mathematical_analysis()
```

---

## 第五部分：Transformer Encoder与位置编码（15分钟）

### 5.1 Transformer Encoder详解

```python
class TransformerEncoderLayer(nn.Module):
    """
    完整的Transformer Encoder层实现
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        # 多头注意力
        self.multihead_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        Transformer Encoder层的前向传播
        
        关键设计：
        1. 残差连接 (Residual Connection)
        2. 层归一化 (Layer Normalization) 
        3. 多头注意力 -> FFN 的顺序
        """
        
        # 第一个子层：多头注意力 + 残差连接 + 层归一化
        attn_output, attn_weights = self.multihead_attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_output))  # 残差连接
        
        # 第二个子层：前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))  # 残差连接
        
        return x, attn_weights

class PositionalEncoding(nn.Module):
    """
    位置编码的完整实现和解释
    """
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        # 计算频率分量
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                           -(math.log(10000.0) / d_model))
        
        # 应用正弦和余弦函数
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数位置
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数位置
        
        # 注册为buffer（不需要梯度，但会随模型移动）
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        """
        return x + self.pe[:, :x.size(1)]
    
    def visualize_encoding(self):
        """
        可视化位置编码
        """
        import matplotlib.pyplot as plt
        
        # 可视化位置编码的前100个位置和前64个维度
        pe_viz = self.pe[0, :100, :64].numpy()
        
        plt.figure(figsize=(12, 8))
        plt.imshow(pe_viz, aspect='auto', cmap='RdBu', vmin=-1, vmax=1)
        plt.colorbar()
        plt.xlabel('嵌入维度')
        plt.ylabel('位置')
        plt.title('位置编码可视化\n(颜色表示编码值的大小)')
        
        # 添加一些关键维度的标注
        for dim in [0, 16, 32, 48]:
            plt.axvline(x=dim, color='white', linestyle='--', alpha=0.7)
            plt.text(dim, 95, f'd={dim}', color='white', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # 绘制不同频率的波形
        plt.figure(figsize=(15, 10))
        
        positions = torch.arange(0, 100).float()
        
        # 选择几个有代表性的维度
        dims_to_plot = [0, 2, 8, 16, 32]
        
        for i, dim in enumerate(dims_to_plot):
            plt.subplot(len(dims_to_plot), 1, i+1)
            
            if dim % 2 == 0:  # 偶数维度（sin）
                freq_factor = math.exp(dim * -(math.log(10000.0) / 64))
                values = torch.sin(positions * freq_factor)
                plt.plot(positions, values, 'b-', linewidth=2)
                plt.title(f'维度 {dim} (sin, 频率={freq_factor:.6f})')
            else:  # 奇数维度（cos）
                freq_factor = math.exp((dim-1) * -(math.log(10000.0) / 64))
                values = torch.cos(positions * freq_factor)
                plt.plot(positions, values, 'r-', linewidth=2)
                plt.title(f'维度 {dim} (cos, 频率={freq_factor:.6f})')
            
            plt.ylabel('编码值')
            plt.grid(True, alpha=0.3)
        
        plt.xlabel('位置')
        plt.tight_layout()
        plt.show()

def explain_positional_encoding():
    """
    深入解释位置编码的设计原理
    """
    print("位置编码的设计原理")
    print("="*50)
    
    print("1. 为什么需要位置编码？")
    print("   - Attention机制本身是排列不变的")
    print("   - 对于序列 [A, B, C] 和 [C, A, B]，注意力输出相同")
    print("   - 但自然语言中位置信息至关重要")
    print("   - 位置编码为每个位置添加唯一标识")
    print()
    
    print("2. 为什么用正弦/余弦函数？")
    print("   - 学习式位置编码：有长度限制")
    print("   - 正弦/余弦编码：可以扩展到训练时未见过的长度")
    print("   - 数学性质：sin(x+k) 和 cos(x+k) 可以表示为 sin(x),cos(x) 的线性组合")
    print("   - 这使得模型可以学习相对位置关系")
    print()
    
    print("3. 频率的选择")
    print("   - 不同维度使用不同频率")
    print("   - 低频：捕获长距离的位置关系")
    print("   - 高频：捕获短距离的位置关系")
    print("   - 频率范围：1 到 10000，指数分布")
    print()
    
    # 演示相对位置的线性表示性质
    d_model = 8
    pos_enc = PositionalEncoding(d_model)
    
    # 计算位置0和位置5的编码
    pos_0 = pos_enc.pe[0, 0, :]  # 位置0
    pos_5 = pos_enc.pe[0, 5, :]  # 位置5
    
    print("4. 相对位置的线性表示性质演示:")
    print(f"位置0的编码: {pos_0[:4].tolist()}")
    print(f"位置5的编码: {pos_5[:4].tolist()}")
    
    # 对于任意位置k，pos(k+5) 应该可以表示为 pos(k) 的线性变换
    # 这里简化演示这个性质
    print("   (这个性质确保了模型可以学习相对位置关系)")
    print()

# 完整的Transformer Encoder
class TransformerEncoder(nn.Module):
    """
    完整的Transformer Encoder实现
    """
    
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_len=5000):
        super().__init__()
        
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        # 多层Encoder
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])
        
        # 嵌入缩放（原论文中的设计）
        self.d_model = d_model
    
    def forward(self, x, mask=None):
        """
        x: [batch_size, seq_len] - token indices
        """
        # 词嵌入 + 缩放
        x = self.embedding(x) * math.sqrt(self.d_model)
        
        # 位置编码
        x = self.pos_encoding(x)
        
        # 通过多层Encoder
        attention_weights = []
        for layer in self.layers:
            x, attn_weights = layer(x, mask)
            attention_weights.append(attn_weights)
        
        return x, attention_weights

# 演示完整的Encoder
def demo_transformer_encoder():
    """
    演示完整的Transformer Encoder
    """
    # 参数设置
    vocab_size = 1000
    d_model = 128
    num_heads = 8
    num_layers = 6
    d_ff = 512
    seq_len = 20
    batch_size = 2
    
    # 创建模型
    encoder = TransformerEncoder(vocab_size, d_model, num_heads, num_layers, d_ff)
    
    # 创建输入（随机token序列）
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    print("Transformer Encoder 演示")
    print("="*40)
    print(f"输入形状: {input_ids.shape}")
    print(f"词汇表大小: {vocab_size}")
    print(f"模型维度: {d_model}")
    print(f"注意力头数: {num_heads}")
    print(f"编码器层数: {num_layers}")
    print()
    
    # 前向传播
    with torch.no_grad():
        output, attention_weights = encoder(input_ids)
    
    print(f"输出形状: {output.shape}")
    print(f"注意力权重层数: {len(attention_weights)}")
    print(f"每层注意力权重形状: {attention_weights[0].shape}")
    
    # 可视化位置编码
    print("\n位置编码可视化:")
    encoder.pos_encoding.visualize_encoding()
    
    return output, attention_weights
```

---

## 实践环节

### 课堂练习1：实现简化版Self-Attention（20分钟）

```python
# 练习：完成以下简化版Self-Attention实现
class SimpleAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # TODO: 初始化Q、K、V的线性变换层
        pass
    
    def forward(self, x):
        """
        实现基本的Self-Attention机制
        x: [batch_size, seq_len, d_model]
        """
        # TODO: 实现以下步骤
        # 1. 通过线性变换得到Q、K、V
        # 2. 计算注意力分数 QK^T
        # 3. 缩放并应用softmax
        # 4. 与V相乘得到输出
        pass

# 测试代码
def test_simple_attention():
    batch_size, seq_len, d_model = 2, 5, 8
    x = torch.randn(batch_size, seq_len, d_model)
    
    attn = SimpleAttention(d_model)
    output = attn(x)
    
    assert output.shape == x.shape, "输出形状应该与输入相同"
    print("测试通过！")

# 提供参考答案
class SimpleAttentionSolution(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.d_model = d_model
    
    def forward(self, x):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_model)
        attention_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, V)
        
        return output
```

### 课堂练习2：注意力权重可视化（15分钟）

```python
def visualize_attention_weights(attention_weights, tokens, save_path=None):
    """
    可视化注意力权重矩阵
    
    Args:
        attention_weights: [seq_len, seq_len] 注意力权重矩阵
        tokens: 序列中的词汇列表
        save_path: 可选的保存路径
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(10, 8))
    
    # 使用seaborn的热力图
    sns.heatmap(
        attention_weights.detach().numpy(),
        xticklabels=tokens,
        yticklabels=tokens,
        cmap='Blues',
        annot=True,
        fmt='.2f',
        square=True,
        cbar_kws={'label': '注意力权重'}
    )
    
    plt.title('Self-Attention 权重可视化', fontsize=16, pad=20)
    plt.xlabel('Key (被关注的词)', fontsize=12)
    plt.ylabel('Query (查询的词)', fontsize=12)
    
    # 旋转x轴标签以避免重叠
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

# 练习：分析句子的注意力模式
def analyze_sentence_attention():
    """
    分析具体句子的注意力模式
    """
    sentence = "The cat sat on the mat"
    tokens = sentence.split()
    
    # 模拟训练好的注意力权重（实际中来自模型）
    # 这里手动创建一些有意义的注意力模式
    attention_matrix = torch.tensor([
        [0.3, 0.1, 0.1, 0.1, 0.3, 0.1],  # The -> The, the
        [0.1, 0.4, 0.2, 0.1, 0.1, 0.1],  # cat -> cat, sat
        [0.1, 0.3, 0.3, 0.1, 0.1, 0.1],  # sat -> cat, sat
        [0.1, 0.1, 0.1, 0.2, 0.1, 0.4],  # on -> on, mat
        [0.3, 0.1, 0.1, 0.1, 0.3, 0.1],  # the -> The, the
        [0.1, 0.2, 0.1, 0.3, 0.1, 0.2]   # mat -> cat, on, mat
    ])
    
    # 可视化
    visualize_attention_weights(attention_matrix, tokens)
    
    # 分析模式
    print("注意力模式分析:")
    print("1. 'The' 和 'the' 相互关注（相同词类）")
    print("2. 'cat' 关注 'sat'（主谓关系）")
    print("3. 'on' 关注 'mat'（介宾关系）")
    print("4. 对角线权重较高（自注意力）")

# 执行练习
analyze_sentence_attention()
```

### 课堂练习3：多头注意力的头部专业化分析（15分钟）

```python
def analyze_head_specialization():
    """
    分析多头注意力的头部专业化现象
    """
    # 模拟8个头的注意力权重
    num_heads = 8
    seq_len = 6
    tokens = ["The", "quick", "brown", "fox", "jumps", "over"]
    
    # 创建不同专业化的头
    heads_attention = torch.zeros(num_heads, seq_len, seq_len)
    
    # Head 0: 语法关系（形容词-名词）
    heads_attention[0, 1, 2] = 0.8  # quick -> brown
    heads_attention[0, 2, 3] = 0.9  # brown -> fox
    
    # Head 1: 动作关系（主语-动词）
    heads_attention[1, 3, 4] = 0.9  # fox -> jumps
    
    # Head 2: 位置关系
    for i in range(seq_len-1):
        heads_attention[2, i, i+1] = 0.7  # 相邻词关注
    
    # Head 3: 长距离依赖
    heads_attention[3, 0, 5] = 0.6  # The -> over (句首-句尾)
    
    # 其他头：随机模式
    for h in range(4, num_heads):
        heads_attention[h] = F.softmax(torch.randn(seq_len, seq_len), dim=-1)
    
    # 归一化
    for h in range(4):
        for i in range(seq_len):
            if heads_attention[h, i].sum() == 0:
                heads_attention[h, i, i] = 1.0  # 自注意力作为默认
            else:
                heads_attention[h, i] = F.softmax(heads_attention[h, i], dim=0)
    
    # 可视化前4个专业化的头
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    head_names = ["语法关系", "动作关系", "位置关系", "长距离依赖"]
    
    for h in range(4):
        row, col = h // 2, h % 2
        ax = axes[row, col]
        
        im = ax.imshow(heads_attention[h], cmap='Blues', aspect='auto')
        ax.set_title(f'Head {h+1}: {head_names[h]}')
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45)
        ax.set_yticklabels(tokens)
        
        # 添加数值标注
        for i in range(seq_len):
            for j in range(seq_len):
                if heads_attention[h, i, j] > 0.1:
                    ax.text(j, i, f'{heads_attention[h, i, j]:.1f}', 
                           ha='center', va='center', fontweight='bold')
        
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.show()
    
    return heads_attention

# 执行分析
head_weights = analyze_head_specialization()
```

---

## 注意力机制可视化工具

### 交互式注意力可视化器

```python
class AttentionVisualizer:
    """
    交互式注意力可视化工具
    """
    
    def __init__(self):
        self.setup_style()
    
    def setup_style(self):
        """设置可视化样式"""
        import matplotlib.pyplot as plt
        plt.style.use('seaborn-v0_8')
        plt.rcParams['font.size'] = 12
        plt.rcParams['figure.figsize'] = (12, 8)
    
    def plot_attention_matrix(self, attention_weights, tokens, head_idx=None, layer_idx=None):
        """
        绘制注意力权重矩阵
        
        Args:
            attention_weights: 注意力权重 [seq_len, seq_len] 或 [num_heads, seq_len, seq_len]
            tokens: 词汇列表
            head_idx: 头的索引（多头注意力）
            layer_idx: 层的索引
        """
        if attention_weights.dim() == 3:  # 多头注意力
            if head_idx is None:
                # 平均所有头
                weights = attention_weights.mean(0)
                title = f"平均注意力权重"
            else:
                weights = attention_weights[head_idx]
                title = f"第{head_idx+1}个头的注意力权重"
        else:
            weights = attention_weights
            title = "注意力权重"
        
        if layer_idx is not None:
            title += f" (第{layer_idx+1}层)"
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制热力图
        im = ax.imshow(weights.detach().numpy(), cmap='Blues', aspect='auto')
        
        # 设置标签
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.set_yticklabels(tokens)
        
        # 添加数值标注
        for i in range(len(tokens)):
            for j in range(len(tokens)):
                text = ax.text(j, i, f'{weights[i, j]:.2f}',
                             ha='center', va='center', 
                             color='white' if weights[i, j] > 0.5 else 'black')
        
        # 设置标题和标签
        ax.set_title(title, fontsize=14, pad=20)
        ax.set_xlabel('Key (被关注的词)', fontsize=12)
        ax.set_ylabel('Query (查询的词)', fontsize=12)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('注意力权重', rotation=270, labelpad=20)
        
        plt.tight_layout()
        plt.show()
    
    def plot_attention_flow(self, attention_weights, tokens, threshold=0.1):
        """
        绘制注意力流图
        """
        import networkx as nx
        
        G = nx.DiGraph()
        
        # 添加节点
        for i, token in enumerate(tokens):
            G.add_node(i, label=token)
        
        # 添加边（基于注意力权重）
        seq_len = len(tokens)
        for i in range(seq_len):
            for j in range(seq_len):
                weight = attention_weights[i, j].item()
                if weight > threshold and i != j:  # 排除自注意力
                    G.add_edge(j, i, weight=weight)
        
        # 布局
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        plt.figure(figsize=(12, 8))
        
        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=1500, alpha=0.8)
        
        # 绘制边（权重决定粗细）
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, edgelist=edges, width=[w*5 for w in weights],
                              alpha=0.6, edge_color='gray', arrows=True, 
                              arrowsize=20, arrowstyle='->')
        
        # 绘制标签
        labels = {i: token for i, token in enumerate(tokens)}
        nx.draw_networkx_labels(G, pos, labels, font_size=12, font_weight='bold')
        
        plt.title('注意力流图 (箭头粗细表示注意力权重)', fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    def compare_heads(self, multihead_attention, tokens, layer_idx=0):
        """
        比较多个注意力头的模式
        """
        num_heads = multihead_attention.shape[0]
        
        # 计算每个头的"专业化分数"
        specialization_scores = []
        for h in range(num_heads):
            # 计算注意力分布的熵（越小越专业化）
            weights = multihead_attention[h]
            entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=-1).mean()
            specialization_scores.append(entropy.item())
        
        # 绘制专业化分数
        plt.figure(figsize=(15, 10))
        
        # 子图1：专业化分数条形图
        plt.subplot(2, 3, 1)
        plt.bar(range(num_heads), specialization_scores)
        plt.xlabel('注意力头')
        plt.ylabel('专业化分数 (熵)')
        plt.title('各头的专业化程度')
        plt.xticks(range(num_heads), [f'Head {i+1}' for i in range(num_heads)])
        
        # 子图2-6：选择最特殊的几个头进行可视化
        sorted_heads = sorted(range(num_heads), key=lambda x: specialization_scores[x])
        selected_heads = sorted_heads[:5]  # 选择5个最专业化的头
        
        for i, head_idx in enumerate(selected_heads):
            plt.subplot(2, 3, i+2)
            
            weights = multihead_attention[head_idx].detach().numpy()
            im = plt.imshow(weights, cmap='Blues', aspect='auto')
            
            plt.title(f'Head {head_idx+1}\n(专业化分数: {specialization_scores[head_idx]:.2f})')
            plt.xticks(range(len(tokens)), tokens, rotation=45, fontsize=8)
            plt.yticks(range(len(tokens)), tokens, fontsize=8)
            
            # 只标注高权重的值
            for x in range(len(tokens)):
                for y in range(len(tokens)):
                    if weights[y, x] > 0.3:
                        plt.text(x, y, f'{weights[y, x]:.1f}', 
                               ha='center', va='center', fontsize=8, fontweight='bold')
        
        plt.tight_layout()
        plt.show()

# 使用示例
def demo_attention_visualizer():
    """
    演示注意力可视化工具的使用
    """
    # 创建示例数据
    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    seq_len = len(tokens)
    
    # 模拟单头注意力
    single_head_attention = F.softmax(torch.randn(seq_len, seq_len), dim=-1)
    
    # 模拟多头注意力
    num_heads = 6
    multihead_attention = torch.stack([
        F.softmax(torch.randn(seq_len, seq_len), dim=-1) 
        for _ in range(num_heads)
    ])
    
    # 创建可视化器
    visualizer = AttentionVisualizer()
    
    print("1. 单头注意力可视化")
    visualizer.plot_attention_matrix(single_head_attention, tokens)
    
    print("2. 注意力流图")
    visualizer.plot_attention_flow(single_head_attention, tokens, threshold=0.15)
    
    print("3. 多头注意力比较")
    visualizer.compare_heads(multihead_attention, tokens)

# 执行演示
demo_attention_visualizer()
```

---

## 学术论文和拓展阅读

### 核心论文

1. **Attention Is All You Need** (2017)
   - 作者：Vaswani et al., Google Brain
   - 链接：https://arxiv.org/abs/1706.03762
   - 重要性：⭐⭐⭐⭐⭐ (Transformer的开山之作)
   - 核心贡献：
     - 提出完全基于注意力的Transformer架构
     - 抛弃了RNN和CNN，纯粹依赖注意力机制
     - 引入Multi-Head Attention和位置编码
   - 阅读重点：
     - Section 3.2: Attention机制详解
     - Section 3.3: 位置编码设计
     - Figure 1: Transformer整体架构图

2. **Neural Machine Translation by Jointly Learning to Align and Translate** (2014)
   - 作者：Bahdanau et al.
   - 链接：https://arxiv.org/abs/1409.0473
   - 重要性：⭐⭐⭐⭐ (注意力机制的起源)
   - 核心贡献：首次在神经机器翻译中引入注意力机制
   - 历史意义：为Transformer的Self-Attention奠定基础

3. **Effective Approaches to Attention-based Neural Machine Translation** (2015)
   - 作者：Luong et al., Stanford
   - 链接：https://arxiv.org/abs/1508.04025
   - 重要性：⭐⭐⭐
   - 核心贡献：改进的注意力机制，提出Global vs Local attention

### 深度理解论文

4. **Self-Attention with Relative Position Representations** (2018)
   - 作者：Shaw et al., Google
   - 链接：https://arxiv.org/abs/1803.02155
   - 核心贡献：改进位置编码，直接建模相对位置关系

5. **Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned** (2019)
   - 作者：Voita et al.
   - 链接：https://arxiv.org/abs/1905.09418
   - 核心发现：多头注意力中只有少数头真正重要，其他可以剪枝

6. **What Does BERT Look At? An Analysis of BERT's Attention** (2019)
   - 作者：Clark et al., Stanford
   - 链接：https://arxiv.org/abs/1906.04341
   - 核心贡献：深入分析BERT的注意力模式，发现语法和语义结构

### 最新进展论文

7. **RoPE: Rotary Position Embedding** (2021)
   - 作者：Su et al.
   - 链接：https://arxiv.org/abs/2104.09864
   - 核心贡献：新的位置编码方法，用于长序列建模

8. **Flash Attention: Fast and Memory-Efficient Exact Attention** (2022)
   - 作者：Dao et al., Stanford
   - 链接：https://arxiv.org/abs/2205.14135
   - 核心贡献：高效的注意力计算算法，显著降低内存消耗

### 拓展阅读材料

#### 博客和教程

1. **The Illustrated Transformer**
   - 作者：Jay Alammar
   - 链接：http://jalammar.github.io/illustrated-transformer/
   - 特点：图文并茂，直观易懂的Transformer解释

2. **The Annotated Transformer**
   - 作者：Harvard NLP Group
   - 链接：http://nlp.seas.harvard.edu/2018/04/03/attention.html
   - 特点：逐行代码注释的完整Transformer实现

3. **Attention? Attention!**
   - 作者：Lilian Weng
   - 链接：https://lilianweng.github.io/posts/2018-06-24-attention/
   - 特点：全面的注意力机制综述

#### 视频课程

1. **CS224N: Natural Language Processing with Deep Learning**
   - 机构：Stanford University
   - 讲师：Christopher Manning
   - 链接：https://web.stanford.edu/class/cs224n/
   - 重点：Lecture 14 - Transformers and Self-Attention

2. **Attention in Deep Learning**
   - 平台：DeepLearning.AI
   - 特点：Andrew Ng团队制作，权威且易懂

#### 代码实现资源

1. **The Annotated Transformer (PyTorch)**
   ```python
   # 参考实现
   # https://github.com/harvardnlp/annotated-transformer
   ```

2. **Transformers Library by Hugging Face**
   ```python
   # 最流行的Transformer实现库
   # pip install transformers
   from transformers import BertModel, GPT2Model
   ```

3. **Attention Visualization Tools**
   ```python
   # BertViz: 交互式注意力可视化
   # https://github.com/jessevig/bertviz
   pip install bertviz
   ```

---

## 课后作业

### 基础作业（必做）

#### 作业1：实现缩放点积注意力（权重：30%）

```python
# 要求：完整实现ScaledDotProductAttention类
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        # TODO: 初始化dropout层
        pass
    
    def forward(self, Q, K, V, mask=None):
        """
        实现缩放点积注意力
        
        Args:
            Q: [batch_size, seq_len, d_k] 查询矩阵
            K: [batch_size, seq_len, d_k] 键矩阵  
            V: [batch_size, seq_len, d_v] 值矩阵
            mask: [batch_size, seq_len, seq_len] 可选的掩码
        
        Returns:
            output: [batch_size, seq_len, d_v] 输出
            attention_weights: [batch_size, seq_len, seq_len] 注意力权重
        """
        # TODO: 实现以下步骤
        # 1. 计算 Q @ K^T
        # 2. 缩放（除以sqrt(d_k)）
        # 3. 应用mask（如果提供）
        # 4. Softmax归一化
        # 5. 应用dropout
        # 6. 乘以V得到最终输出
        pass

# 测试用例
def test_scaled_attention():
    batch_size, seq_len, d_k, d_v = 2, 4, 8, 8
    
    Q = torch.randn(batch_size, seq_len, d_k)
    K = torch.randn(batch_size, seq_len, d_k)
    V = torch.randn(batch_size, seq_len, d_v)
    
    attention = ScaledDotProductAttention()
    output, weights = attention(Q, K, V)
    
    # 检查输出形状
    assert output.shape == (batch_size, seq_len, d_v)
    assert weights.shape == (batch_size, seq_len, seq_len)
    
    # 检查注意力权重是否归一化
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size, seq_len))
    
    print("✅ 测试通过！")
```

#### 作业2：多头注意力头数实验（权重：25%）

```python
# 要求：实验不同头数对模型性能的影响
def experiment_head_numbers():
    """
    实验目标：
    1. 使用相同的数据，比较1, 2, 4, 8, 16头的注意力效果
    2. 分析计算时间和内存使用
    3. 可视化不同头数的注意力模式
    4. 撰写实验报告
    """
    
    # TODO: 设计实验
    # 1. 创建简单的序列分类任务
    # 2. 使用不同头数的MultiHeadAttention
    # 3. 记录训练时间、准确率、内存使用
    # 4. 生成可视化图表
    # 5. 分析结果并得出结论
    
    pass

# 提供实验框架
class HeadNumberExperiment:
    def __init__(self, vocab_size=1000, d_model=128, seq_len=32):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seq_len = seq_len
        self.results = {}
    
    def run_experiment(self, head_numbers=[1, 2, 4, 8, 16]):
        for num_heads in head_numbers:
            print(f"测试 {num_heads} 个头...")
            # TODO: 实现实验逻辑
            pass
    
    def plot_results(self):
        # TODO: 绘制结果图表
        pass
```

#### 作业3：注意力模式分析（权重：25%）

```python
# 要求：分析预训练模型的注意力模式
def analyze_attention_patterns():
    """
    使用Hugging Face的预训练BERT模型，分析以下句子的注意力模式：
    
    句子列表：
    1. "The quick brown fox jumps over the lazy dog."
    2. "She sells seashells by the seashore."
    3. "How much wood would a woodchuck chuck if a woodchuck could chuck wood?"
    
    分析要求：
    1. 提取每层每头的注意力权重
    2. 识别语法关系（主谓、动宾、修饰等）
    3. 分析长距离依赖关系
    4. 比较不同层的注意力模式差异
    5. 撰写分析报告
    """
    from transformers import BertTokenizer, BertModel
    
    # TODO: 加载预训练模型
    # TODO: 处理输入句子
    # TODO: 提取注意力权重
    # TODO: 可视化分析
    # TODO: 撰写报告
    
    pass
```

### 进阶作业（选做）

#### 进阶作业1：位置编码对比实验（权重：20%）

```python
# 要求：实现并比较不同的位置编码方法
class PositionEncodingComparison:
    def __init__(self, d_model, max_len=1000):
        self.d_model = d_model
        self.max_len = max_len
    
    def sinusoidal_encoding(self):
        """原始的正弦位置编码"""
        # TODO: 实现
        pass
    
    def learned_encoding(self):
        """可学习的位置编码"""
        # TODO: 实现
        pass
    
    def relative_encoding(self):
        """相对位置编码"""
        # TODO: 实现
        pass
    
    def compare_encodings(self):
        """比较不同编码方法在长序列上的效果"""
        # TODO: 设计实验比较
        pass
```

### 作业提交要求

1. **代码实现**（60%）
   - 代码正确性和完整性
   - 代码风格和注释质量
   - 测试用例的覆盖度

2. **实验报告**（30%）
   - 实验设计的合理性
   - 结果分析的深度
   - 结论的准确性

3. **可视化质量**（10%）
   - 图表的清晰度和美观度
   - 可视化的信息量
   - 交互性（如果实现）

### 评分标准

- **优秀 (90-100分)**：完成所有基础作业和至少一个进阶作业，代码实现正确，分析深入，有创新点
- **良好 (80-89分)**：完成所有基础作业，代码实现基本正确，分析较为全面
- **及格 (70-79分)**：完成大部分基础作业，代码有一些问题但基本功能正确
- **不及格 (<70分)**：未完成基础作业或代码存在严重错误

### 提交方式

1. 将所有代码放在一个Jupyter Notebook中
2. 包含详细的markdown说明和分析
3. 提交到课程网站或发送邮件
4. 截止时间：下周一课前

---

## 下节课预告：Transformer架构与应用（下）

### 下节课内容概览

1. **完整Transformer架构**
   - Encoder-Decoder结构
   - Cross-Attention机制
   - 训练技巧和优化方法

2. **BERT vs GPT**
   - 双向编码器 vs 单向解码器
   - 预训练任务对比
   - 应用场景分析

3. **大语言模型原理**
   - 从GPT-1到GPT-4的演进
   - 涌现能力和规模效应
   - In-Context Learning原理

4. **实际应用案例**
   - 文本分类和情感分析
   - 机器翻译实现
   - 文本生成应用

### 课前准备

1. 复习本节课的Self-Attention和Multi-Head Attention
2. 完成课后作业中的基础部分
3. 阅读"Attention Is All You Need"论文的Section 3.1-3.3
4. 思考问题：为什么需要Encoder-Decoder结构？

---

## 总结

本节课我们深入学习了注意力机制与Transformer的核心组件：

### 关键收获

1. **理论理解**
   - 从RNN到Transformer的技术演进
   - 注意力机制的数学原理和直觉理解
   - Self-Attention的完整计算过程
   - Multi-Head Attention的设计动机

2. **技术实现**
   - 完整的PyTorch代码实现
   - 注意力权重的可视化方法
   - 位置编码的原理和实现

3. **实践能力**
   - 能够实现基础的注意力机制
   - 能够分析和可视化注意力模式
   - 理解多头注意力的专业化现象

### 思考题

1. 为什么Self-Attention可以并行计算，而RNN不行？
2. Multi-Head Attention中的"头"是如何实现专业化的？
3. 位置编码为什么使用正弦/余弦函数而不是简单的位置索引？
4. 如何解决Transformer在长序列上的计算复杂度问题？

**下周我们将继续深入学习Transformer的完整架构和实际应用！**

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "\u5206\u6790\u6e90\u6559\u6848\u7b2c11\u8bfe\u65f6\u5185\u5bb9\uff0c\u63d0\u53d6\u6838\u5fc3\u77e5\u8bc6\u70b9", "status": "completed", "activeForm": "\u5206\u6790\u6e90\u6559\u6848\u7b2c11\u8bfe\u65f6\u5185\u5bb9"}, {"content": "\u8bbe\u8ba1120\u5206\u949f\u8bfe\u7a0b\u7ed3\u6784\u548c\u65f6\u95f4\u5206\u914d", "status": "completed", "activeForm": "\u8bbe\u8ba1120\u5206\u949f\u8bfe\u7a0b\u7ed3\u6784\u548c\u65f6\u95f4\u5206\u914d"}, {"content": "\u521b\u5efa\u4e3b\u8bfe\u4ef6\u6587\u4ef6\u5e76\u6dfb\u52a0\u6ce8\u610f\u529b\u673a\u5236\u57fa\u7840\u5185\u5bb9", "status": "completed", "activeForm": "\u521b\u5efa\u4e3b\u8bfe\u4ef6\u6587\u4ef6\u5e76\u6dfb\u52a0\u6ce8\u610f\u529b\u673a\u5236\u57fa\u7840\u5185\u5bb9"}, {"content": "\u5b8c\u5584Self-Attention\u548cMulti-Head Attention\u7684\u5b9e\u73b0\u4ee3\u7801", "status": "completed", "activeForm": "\u5b8c\u5584Self-Attention\u548cMulti-Head Attention\u7684\u5b9e\u73b0\u4ee3\u7801"}, {"content": "\u6dfb\u52a0Transformer Encoder\u6df1\u5ea6\u89e3\u6790\u548c\u4f4d\u7f6e\u7f16\u7801\u8be6\u89e3", "status": "completed", "activeForm": "\u6dfb\u52a0Transformer Encoder\u6df1\u5ea6\u89e3\u6790\u548c\u4f4d\u7f6e\u7f16\u7801\u8be6\u89e3"}, {"content": "\u5b8c\u5584\u8bfe\u4ef6\u7684\u5b9e\u8df5\u73af\u8282\u548c\u8bfe\u540e\u4f5c\u4e1a\u90e8\u5206", "status": "in_progress", "activeForm": "\u5b8c\u5584\u8bfe\u4ef6\u7684\u5b9e\u8df5\u73af\u8282\u548c\u8bfe\u540e\u4f5c\u4e1a\u90e8\u5206"}, {"content": "\u96c6\u6210\u6ce8\u610f\u529b\u53ef\u89c6\u5316\u5de5\u5177\u548c\u5b66\u672f\u8bba\u6587\u94fe\u63a5", "status": "pending", "activeForm": "\u96c6\u6210\u6ce8\u610f\u529b\u53ef\u89c6\u5316\u5de5\u5177\u548c\u5b66\u672f\u8bba\u6587\u94fe\u63a5"}]