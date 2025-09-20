# 课时11：注意力机制与Transformer(上)（重写草稿，待审）

## 学习目标（Learning Objectives）
- 理解注意力机制的基本概念和动机
- 掌握自注意力（Self-Attention）的工作原理
- 学会Transformer编码器的结构和功能
- 了解位置编码和多头注意力机制
- 能够实现简单的注意力机制

## 第一部分：从人类注意力到机器注意力

### 1.1 人类注意力的启发

想象你在嘈杂的咖啡厅里和朋友聊天：

```python
def human_attention_analogy():
    """人类注意力机制的类比"""
    
    print("=== 人类注意力机制 ===")
    print("场景：在咖啡厅里和朋友对话")
    print()
    print("环境中的信息：")
    print("- 朋友的声音 (重要)")
    print("- 背景音乐 (不重要)")
    print("- 其他人的对话 (不重要)")
    print("- 咖啡机的声音 (不重要)")
    print("- 朋友的手势 (重要)")
    print()
    print("注意力机制的作用：")
    print("1. 选择性关注：重点听朋友的话")
    print("2. 动态调整：根据对话内容调整关注点")
    print("3. 多模态：同时关注声音和视觉信息")
    print("4. 上下文相关：基于对话历史理解当前内容")

human_attention_analogy()
```

### 1.2 传统RNN的局限性

在Transformer出现之前，RNN是处理序列数据的主要方法：

```python
import numpy as np

def rnn_limitations_demo():
    """演示RNN的局限性"""
    
    print("\n=== RNN处理长序列的问题 ===")
    
    # 模拟一个长句子
    sentence = "The cat that the dog that the boy saw chased ran away"
    words = sentence.split()
    
    print(f"句子: {sentence}")
    print(f"长度: {len(words)} 个词")
    print()
    
    # RNN处理过程模拟
    print("RNN处理过程：")
    hidden_states = []
    
    for i, word in enumerate(words):
        # 模拟隐藏状态的衰减
        decay_factor = 0.9 ** i  # 信息随时间衰减
        importance = 1.0 * decay_factor
        
        hidden_states.append(importance)
        print(f"步骤 {i+1}: '{word}' → 隐藏状态重要性: {importance:.3f}")
    
    print("\n问题分析：")
    print("1. 梯度消失：早期信息逐渐丢失")
    print("2. 顺序依赖：必须按顺序处理，无法并行")
    print("3. 长距离依赖：难以建立远距离词汇的联系")
    print("4. 信息瓶颈：所有信息都要压缩到固定大小的隐藏状态")
    
    # 可视化信息衰减
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(12, 4))
    plt.plot(range(1, len(words)+1), hidden_states, 'b-o')
    plt.xlabel('时间步')
    plt.ylabel('信息重要性')
    plt.title('RNN中信息的衰减')
    plt.grid(True)
    plt.show()

rnn_limitations_demo()
```

## 第二部分：注意力机制的核心思想

### 2.1 注意力机制的直觉

注意力机制让模型能够"看到"整个输入序列，并动态决定关注哪些部分：

```python
def attention_intuition():
    """注意力机制的直觉理解"""
    
    print("=== 注意力机制的核心思想 ===")
    
    # 示例：机器翻译
    english = ["I", "love", "machine", "learning"]
    chinese = ["我", "喜欢", "机器", "学习"]
    
    print("机器翻译示例：")
    print(f"英文: {' '.join(english)}")
    print(f"中文: {' '.join(chinese)}")
    print()
    
    # 模拟注意力权重
    attention_weights = {
        "我": {"I": 0.9, "love": 0.05, "machine": 0.03, "learning": 0.02},
        "喜欢": {"I": 0.1, "love": 0.8, "machine": 0.05, "learning": 0.05},
        "机器": {"I": 0.02, "love": 0.03, "machine": 0.9, "learning": 0.05},
        "学习": {"I": 0.02, "love": 0.03, "machine": 0.05, "learning": 0.9}
    }
    
    print("注意力权重矩阵：")
    print("(每行表示中文词对英文词的注意力分布)")
    print()
    
    for chinese_word in chinese:
        weights = attention_weights[chinese_word]
        print(f"{chinese_word}: ", end="")
        for eng_word in english:
            weight = weights[eng_word]
            print(f"{eng_word}({weight:.2f}) ", end="")
        print()
    
    print("\n注意力机制的优势：")
    print("1. 全局视野：能看到整个输入序列")
    print("2. 动态关注：根据当前需要调整关注点")
    print("3. 并行计算：所有位置可以同时计算")
    print("4. 可解释性：注意力权重提供了模型决策的线索")

attention_intuition()
```

### 2.2 注意力机制的数学表示

```python
def attention_mathematics():
    """注意力机制的数学原理"""
    
    print("\n=== 注意力机制的数学表示 ===")
    
    print("基本公式：")
    print("Attention(Q, K, V) = softmax(QK^T / √d_k)V")
    print()
    print("其中：")
    print("- Q (Query): 查询矩阵，表示'我想要什么信息'")
    print("- K (Key): 键矩阵，表示'我有什么信息'")
    print("- V (Value): 值矩阵，表示'具体的信息内容'")
    print("- d_k: 键向量的维度，用于缩放")
    print()
    
    # 简单的注意力计算示例
    def simple_attention_example():
        """简单的注意力计算示例"""
        
        # 假设我们有3个词的表示
        seq_len = 3
        d_model = 4
        
        # 随机初始化Q, K, V
        np.random.seed(42)
        Q = np.random.randn(seq_len, d_model)
        K = np.random.randn(seq_len, d_model)
        V = np.random.randn(seq_len, d_model)
        
        print("示例计算：")
        print(f"序列长度: {seq_len}")
        print(f"特征维度: {d_model}")
        print()
        
        # 计算注意力分数
        scores = np.dot(Q, K.T) / np.sqrt(d_model)
        print("注意力分数矩阵 (QK^T / √d_k):")
        print(scores)
        print()
        
        # 应用softmax
        def softmax(x):
            exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
            return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        
        attention_weights = softmax(scores)
        print("注意力权重矩阵 (softmax后):")
        print(attention_weights)
        print()
        
        # 计算输出
        output = np.dot(attention_weights, V)
        print("注意力输出:")
        print(output)
        
        return attention_weights, output
    
    weights, output = simple_attention_example()

attention_mathematics()
```

## 第三部分：自注意力机制（Self-Attention）

### 3.1 自注意力的概念

自注意力是注意力机制的特殊形式，序列中的每个元素都关注序列中的所有元素：

```python
class SelfAttention:
    """自注意力机制实现"""
    
    def __init__(self, d_model):
        self.d_model = d_model
        
        # 初始化权重矩阵
        self.W_q = np.random.randn(d_model, d_model) * 0.1
        self.W_k = np.random.randn(d_model, d_model) * 0.1
        self.W_v = np.random.randn(d_model, d_model) * 0.1
    
    def forward(self, x):
        """前向传播"""
        # x: (seq_len, d_model)
        
        # 计算Q, K, V
        Q = np.dot(x, self.W_q)  # (seq_len, d_model)
        K = np.dot(x, self.W_k)  # (seq_len, d_model)
        V = np.dot(x, self.W_v)  # (seq_len, d_model)
        
        # 计算注意力分数
        scores = np.dot(Q, K.T) / np.sqrt(self.d_model)
        
        # 应用softmax
        attention_weights = self.softmax(scores)
        
        # 计算输出
        output = np.dot(attention_weights, V)
        
        return output, attention_weights
    
    def softmax(self, x):
        """Softmax函数"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def self_attention_demo():
    """自注意力演示"""
    
    print("=== 自注意力机制演示 ===")
    
    # 创建示例输入
    sentence = ["The", "cat", "sat", "on", "the", "mat"]
    seq_len = len(sentence)
    d_model = 8
    
    # 随机初始化词嵌入
    np.random.seed(42)
    embeddings = np.random.randn(seq_len, d_model)
    
    print(f"输入句子: {' '.join(sentence)}")
    print(f"序列长度: {seq_len}")
    print(f"嵌入维度: {d_model}")
    print()
    
    # 创建自注意力层
    self_attn = SelfAttention(d_model)
    
    # 前向传播
    output, attention_weights = self_attn.forward(embeddings)
    
    print("注意力权重矩阵:")
    print("(行：查询词，列：被关注的词)")
    
    # 打印注意力权重
    print("     ", end="")
    for word in sentence:
        print(f"{word:>8}", end="")
    print()
    
    for i, query_word in enumerate(sentence):
        print(f"{query_word:>5}", end="")
        for j in range(seq_len):
            print(f"{attention_weights[i, j]:8.3f}", end="")
        print()
    
    print("\n观察：")
    print("- 对角线值较高：词语倾向于关注自己")
    print("- 'the'和'mat'可能有较高的关联")
    print("- 'cat'和'sat'可能因为语法关系有关联")

self_attention_demo()
```

### 3.2 多头注意力（Multi-Head Attention）

多头注意力允许模型同时关注不同类型的信息：

```python
class MultiHeadAttention:
    """多头注意力机制"""
    
    def __init__(self, d_model, num_heads):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 为每个头初始化权重
        self.W_q = np.random.randn(num_heads, d_model, self.d_k) * 0.1
        self.W_k = np.random.randn(num_heads, d_model, self.d_k) * 0.1
        self.W_v = np.random.randn(num_heads, d_model, self.d_k) * 0.1
        
        # 输出投影
        self.W_o = np.random.randn(d_model, d_model) * 0.1
    
    def forward(self, x):
        """前向传播"""
        seq_len, d_model = x.shape
        
        # 存储每个头的输出
        head_outputs = []
        
        for h in range(self.num_heads):
            # 计算第h个头的Q, K, V
            Q_h = np.dot(x, self.W_q[h])  # (seq_len, d_k)
            K_h = np.dot(x, self.W_k[h])  # (seq_len, d_k)
            V_h = np.dot(x, self.W_v[h])  # (seq_len, d_k)
            
            # 计算注意力
            scores = np.dot(Q_h, K_h.T) / np.sqrt(self.d_k)
            attention_weights = self.softmax(scores)
            head_output = np.dot(attention_weights, V_h)
            
            head_outputs.append(head_output)
        
        # 拼接所有头的输出
        concat_output = np.concatenate(head_outputs, axis=-1)
        
        # 输出投影
        final_output = np.dot(concat_output, self.W_o)
        
        return final_output
    
    def softmax(self, x):
        """Softmax函数"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def multi_head_attention_demo():
    """多头注意力演示"""
    
    print("\n=== 多头注意力机制 ===")
    
    d_model = 8
    num_heads = 2
    seq_len = 4
    
    print(f"模型维度: {d_model}")
    print(f"注意力头数: {num_heads}")
    print(f"每个头的维度: {d_model // num_heads}")
    print()
    
    # 创建示例输入
    np.random.seed(42)
    x = np.random.randn(seq_len, d_model)
    
    # 创建多头注意力
    mha = MultiHeadAttention(d_model, num_heads)
    
    # 前向传播
    output = mha.forward(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print()
    
    print("多头注意力的优势:")
    print("1. 并行关注：不同头关注不同类型的关系")
    print("2. 表示丰富：增加模型的表达能力")
    print("3. 稳定训练：多个头提供冗余，增强鲁棒性")
    print("4. 可解释性：不同头可能学到不同的语言现象")

multi_head_attention_demo()
```

## 第四部分：位置编码（Positional Encoding）

### 4.1 为什么需要位置编码？

注意力机制本身是位置无关的，需要额外的位置信息：

```python
def positional_encoding_demo():
    """位置编码演示"""
    
    print("=== 位置编码的必要性 ===")
    
    # 两个不同顺序的句子
    sentence1 = ["John", "loves", "Mary"]
    sentence2 = ["Mary", "loves", "John"]
    
    print(f"句子1: {' '.join(sentence1)}")
    print(f"句子2: {' '.join(sentence2)}")
    print()
    print("问题：如果没有位置信息，注意力机制无法区分这两个句子！")
    print()
    
    # 正弦位置编码
    def sinusoidal_positional_encoding(seq_len, d_model):
        """正弦位置编码"""
        pe = np.zeros((seq_len, d_model))
        
        for pos in range(seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = np.sin(pos / (10000 ** (i / d_model)))
                if i + 1 < d_model:
                    pe[pos, i + 1] = np.cos(pos / (10000 ** (i / d_model)))
        
        return pe
    
    # 生成位置编码
    seq_len = 10
    d_model = 8
    pe = sinusoidal_positional_encoding(seq_len, d_model)
    
    print("正弦位置编码矩阵:")
    print("(行：位置，列：维度)")
    print(pe)
    print()
    
    print("位置编码的特点:")
    print("1. 确定性：相同位置总是产生相同的编码")
    print("2. 相对位置：能够表示词语间的相对距离")
    print("3. 外推性：能够处理比训练时更长的序列")
    print("4. 周期性：使用不同频率的正弦和余弦函数")
    
    # 可视化位置编码
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(12, 6))
    plt.imshow(pe.T, cmap='RdYlBu', aspect='auto')
    plt.colorbar()
    plt.xlabel('位置')
    plt.ylabel('维度')
    plt.title('正弦位置编码可视化')
    plt.show()

positional_encoding_demo()
```

## 第五部分：Transformer编码器

### 5.1 编码器层的结构

```python
class TransformerEncoderLayer:
    """Transformer编码器层"""
    
    def __init__(self, d_model, num_heads, d_ff):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        
        # 多头注意力
        self.multi_head_attention = MultiHeadAttention(d_model, num_heads)
        
        # 前馈网络权重
        self.W1 = np.random.randn(d_model, d_ff) * 0.1
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * 0.1
        self.b2 = np.zeros(d_model)
        
        # Layer Norm参数
        self.gamma1 = np.ones(d_model)
        self.beta1 = np.zeros(d_model)
        self.gamma2 = np.ones(d_model)
        self.beta2 = np.zeros(d_model)
    
    def layer_norm(self, x, gamma, beta, eps=1e-6):
        """Layer Normalization"""
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return gamma * (x - mean) / np.sqrt(var + eps) + beta
    
    def relu(self, x):
        """ReLU激活函数"""
        return np.maximum(0, x)
    
    def forward(self, x):
        """前向传播"""
        # 多头注意力 + 残差连接 + Layer Norm
        attn_output = self.multi_head_attention.forward(x)
        x1 = self.layer_norm(x + attn_output, self.gamma1, self.beta1)
        
        # 前馈网络
        ff_output = np.dot(self.relu(np.dot(x1, self.W1) + self.b1), self.W2) + self.b2
        
        # 残差连接 + Layer Norm
        x2 = self.layer_norm(x1 + ff_output, self.gamma2, self.beta2)
        
        return x2

def transformer_encoder_demo():
    """Transformer编码器演示"""
    
    print("=== Transformer编码器层 ===")
    
    # 参数设置
    seq_len = 6
    d_model = 8
    num_heads = 2
    d_ff = 16
    
    print(f"序列长度: {seq_len}")
    print(f"模型维度: {d_model}")
    print(f"注意力头数: {num_heads}")
    print(f"前馈网络维度: {d_ff}")
    print()
    
    # 创建编码器层
    encoder_layer = TransformerEncoderLayer(d_model, num_heads, d_ff)
    
    # 创建输入（词嵌入 + 位置编码）
    np.random.seed(42)
    word_embeddings = np.random.randn(seq_len, d_model)
    
    def sinusoidal_pe(seq_len, d_model):
        pe = np.zeros((seq_len, d_model))
        for pos in range(seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = np.sin(pos / (10000 ** (i / d_model)))
                if i + 1 < d_model:
                    pe[pos, i + 1] = np.cos(pos / (10000 ** (i / d_model)))
        return pe
    
    pos_encoding = sinusoidal_pe(seq_len, d_model)
    input_embeddings = word_embeddings + pos_encoding
    
    # 前向传播
    output = encoder_layer.forward(input_embeddings)
    
    print(f"输入形状: {input_embeddings.shape}")
    print(f"输出形状: {output.shape}")
    print()
    
    print("编码器层的组成:")
    print("1. 多头自注意力机制")
    print("2. 残差连接 + Layer Normalization")
    print("3. 位置前馈网络 (FFN)")
    print("4. 残差连接 + Layer Normalization")

transformer_encoder_demo()
```

## 课堂总结

### 今天学到的核心概念

1. **注意力机制**：让模型动态关注输入的不同部分
2. **自注意力**：序列内部元素之间的相互关注
3. **多头注意力**：并行关注不同类型的信息
4. **位置编码**：为无位置感知的注意力机制添加位置信息
5. **Transformer编码器**：注意力+前馈网络的强大组合

### 关键优势

- **并行计算**：不像RNN需要顺序处理
- **长距离依赖**：能够直接建立远距离元素的联系
- **可解释性**：注意力权重提供模型决策的线索
- **灵活性**：适用于各种序列到序列的任务

### 思考题

1. 为什么Transformer能够并行计算而RNN不能？
2. 多头注意力中的不同头可能学到什么不同的模式？
3. 位置编码为什么使用正弦和余弦函数？

### 下节预告

下节课我们将学习Transformer的完整架构，包括解码器、BERT与GPT的区别，以及Transformer在各个领域的应用。

**预习建议**：思考编码器-解码器架构的作用，以及BERT和GPT这两种不同的预训练方式。
