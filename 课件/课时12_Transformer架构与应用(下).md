# 课时12：Transformer架构与应用（下）

## 课程信息
- **课时时长**：120分钟
- **授课对象**：高中AI社团
- **前置知识**：课时11 Transformer基础、注意力机制
- **难度等级**：⭐⭐⭐⭐☆

## 学习目标

### 知识目标
1. 深入理解Transformer Encoder-Decoder完整架构
2. 掌握BERT和GPT两大主流模型的原理差异
3. 理解预训练和微调的技术原理
4. 了解大语言模型的工作机制
5. 掌握HuggingFace Transformers库的实际使用

### 能力目标
1. 能够实现完整的Transformer模型
2. 能够使用预训练模型进行文本分类和生成任务
3. 能够理解和应用Prompt Engineering技巧
4. 具备分析现代NLP应用的能力

### 素养目标
1. 培养对人工智能前沿技术的探索精神
2. 建立对AI技术发展趋势的敏感度
3. 增强将理论知识应用于实践的能力

---

## 第一部分：Transformer完整架构深度解析（30分钟）

### 1.1 回顾：从Attention到Transformer

```
【Transformer架构演进示意图】

RNN时代:  词1 → 词2 → 词3 → ...
           串行处理，慢且会遗忘

Attention时代: 词1 ↔ 词2 ↔ 词3
             所有词都可以直接“对话”

Transformer:  完全基于注意力的架构
             • 并行计算
             • 长距离依赖
             • 可解释性
```

让我们从注意力机制的进化开始理解Transformer：

```python
# 传统RNN的问题
class RNNProblems:
    """
    RNN的三大问题：
    1. 序列处理 - 无法并行计算
    2. 长期依赖 - 梯度消失问题
    3. 信息瓶颈 - 隐状态容量有限
    """
    
    def process_sequence(self, tokens):
        hidden_state = self.init_hidden()
        for token in tokens:  # 必须按顺序处理
            hidden_state = self.step(token, hidden_state)
        return hidden_state  # 所有信息压缩在一个向量中

# Transformer的革命性改进
class TransformerAdvantages:
    """
    Transformer的三大优势：
    1. 并行计算 - 所有位置同时处理
    2. 长距离依赖 - 直接连接任意位置
    3. 灵活表示 - 每个位置保持独立表示
    """
    
    def process_sequence(self, tokens):
        # 所有token同时处理
        embeddings = self.embed(tokens)
        # 所有位置之间直接交互
        attended = self.multi_head_attention(embeddings)
        return attended  # 每个位置保持独立的丰富表示
```

**🤔 思考题1**：为什么Transformer能够并行处理序列，而RNN不能？

### 1.2 Transformer Block深度剖析

让我们详细实现一个Transformer Block，理解每个组件的作用：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    """多头注意力机制 - Transformer的核心"""
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 线性变换层
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def forward(self, query, key, value, mask=None):
        batch_size, seq_len = query.size(0), query.size(1)
        
        # 1. 线性变换和重塑
        Q = self.w_q(query).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # 2. 计算注意力
        attention_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 3. 拼接多头结果
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        
        # 4. 最终线性变换
        return self.w_o(attention_output)
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # 应用掩码（如果有）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 软最大化
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重
        return torch.matmul(attention_weights, V)

class PositionwiseFeedForward(nn.Module):
    """位置前馈网络 - 为每个位置独立应用"""
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

class TransformerBlock(nn.Module):
    """标准Transformer块 - 注意力 + 前馈网络"""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        # 子层1：多头注意力
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        # 子层2：前馈网络
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # 子层1：自注意力 + 残差连接 + 层归一化
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 子层2：前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x
```

**🔍 代码分析**：每个Transformer Block包含两个子层，每个子层都使用残差连接和层归一化。这种设计有什么好处？

### 1.3 位置编码的重要性

Transformer缺乏固有的位置信息，位置编码弥补了这个缺陷：

```python
class PositionalEncoding(nn.Module):
    """正弦位置编码 - 为序列添加位置信息"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        # 计算除数项
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(math.log(10000.0) / d_model))
        
        # 应用正弦和余弦函数
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数位置
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数位置
        
        pe = pe.unsqueeze(0)  # 添加批次维度
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# 位置编码的可视化
def visualize_positional_encoding():
    """可视化位置编码模式"""
    import matplotlib.pyplot as plt
    
    d_model, max_len = 512, 100
    pe = PositionalEncoding(d_model, max_len)
    
    # 获取位置编码
    encoding = pe.pe.squeeze(0)[:max_len, :].numpy()
    
    plt.figure(figsize=(12, 8))
    plt.imshow(encoding.T, cmap='viridis', aspect='auto')
    plt.xlabel('Position')
    plt.ylabel('Encoding Dimension')
    plt.title('Positional Encoding Visualization')
    plt.colorbar()
    plt.show()
```

**💡 思考**：为什么使用正弦和余弦函数而不是简单的线性编码？

---

## 第二部分：Encoder-Decoder架构详解（25分钟）

### 2.1 完整Transformer架构

```
【Transformer完整架构示意图】

输入文本
    ↓
[编码器 Encoder]
 • 多层Transformer块
 • Self-Attention
 • 位置编码
    ↓
[解码器 Decoder] 
 • 多层Transformer块
 • 掉譽Self-Attention 
 • Cross-Attention
    ↓
输出文本
```

现在让我们实现完整的Transformer模型：

```python
class TransformerEncoder(nn.Module):
    """Transformer编码器 - 理解输入序列"""
    
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class TransformerDecoderBlock(nn.Module):
    """Transformer解码器块 - 包含掩码自注意力和交叉注意力"""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        # 掩码自注意力
        self.masked_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        # 编码器-解码器注意力（交叉注意力）
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        
        # 前馈网络
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, encoder_output, self_mask=None, cross_mask=None):
        # 1. 掩码自注意力
        attn_output = self.masked_attention(x, x, x, self_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 2. 编码器-解码器注意力
        cross_attn_output = self.cross_attention(x, encoder_output, encoder_output, cross_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))
        
        # 3. 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x

class TransformerDecoder(nn.Module):
    """Transformer解码器 - 生成输出序列"""
    
    def __init__(self, num_layers, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, encoder_output, self_mask=None, cross_mask=None):
        for layer in self.layers:
            x = layer(x, encoder_output, self_mask, cross_mask)
        return self.norm(x)

class Transformer(nn.Module):
    """完整的Transformer模型 - 用于序列到序列任务"""
    
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, 
                 num_layers=6, num_heads=8, d_ff=2048, max_len=5000, dropout=0.1):
        super().__init__()
        
        # 嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        # 编码器和解码器
        self.encoder = TransformerEncoder(num_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = TransformerDecoder(num_layers, d_model, num_heads, d_ff, dropout)
        
        # 输出投影
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        
        # 缩放因子
        self.scale = math.sqrt(d_model)
        
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # 编码器处理
        src_emb = self.pos_encoding(self.src_embedding(src) * self.scale)
        encoder_output = self.encoder(src_emb, src_mask)
        
        # 解码器处理
        tgt_emb = self.pos_encoding(self.tgt_embedding(tgt) * self.scale)
        decoder_output = self.decoder(tgt_emb, encoder_output, tgt_mask, src_mask)
        
        # 输出投影
        output = self.output_projection(decoder_output)
        
        return output
    
    def generate_mask(self, src, tgt):
        """生成注意力掩码"""
        # 源序列掩码（填充掩码）
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        
        # 目标序列掩码（填充 + 因果掩码）
        tgt_len = tgt.size(1)
        tgt_pad_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)
        tgt_causal_mask = torch.tril(torch.ones(tgt_len, tgt_len)).bool()
        tgt_mask = tgt_pad_mask & tgt_causal_mask
        
        return src_mask, tgt_mask
```

### 2.2 三种注意力机制详解

Transformer中包含三种不同的注意力机制：

```python
class AttentionTypes:
    """Transformer中的三种注意力类型"""
    
    def __init__(self, model):
        self.model = model
    
    def self_attention_encoder(self, x):
        """编码器自注意力：每个位置关注输入序列的所有位置"""
        # Query, Key, Value都来自同一个输入
        # 用途：理解输入序列的内部关系
        return self.model.encoder.layers[0].attention(x, x, x)
    
    def masked_self_attention_decoder(self, x, mask):
        """解码器掩码自注意力：只能关注之前的位置"""
        # Query, Key, Value都来自解码器输入
        # 掩码确保不会"看到未来"
        return self.model.decoder.layers[0].masked_attention(x, x, x, mask)
    
    def cross_attention(self, decoder_x, encoder_output):
        """交叉注意力：解码器关注编码器的输出"""
        # Query来自解码器，Key和Value来自编码器
        # 用途：将编码器的理解传递给解码器
        return self.model.decoder.layers[0].cross_attention(
            decoder_x, encoder_output, encoder_output
        )

# 注意力可视化
def visualize_attention(model, src_tokens, tgt_tokens):
    """可视化注意力权重"""
    import matplotlib.pyplot as plt
    
    model.eval()
    with torch.no_grad():
        # 获取注意力权重
        src_emb = model.src_embedding(src_tokens)
        encoder_output = model.encoder(src_emb)
        
        # 提取第一层的注意力权重
        attention_weights = model.encoder.layers[0].attention.last_attention_weights
        
        # 可视化
        plt.figure(figsize=(10, 8))
        plt.imshow(attention_weights[0, 0].cpu().numpy(), cmap='Blues')
        plt.xlabel('Key Position')
        plt.ylabel('Query Position')
        plt.title('Self-Attention Weights')
        plt.colorbar()
        plt.show()
```

**🎯 实践环节1**：使用上面的代码，创建一个小型Transformer模型，并可视化其注意力权重。

---

## 第三部分：BERT vs GPT - 两大AI巨头对决（25分钟）

### 3.1 BERT：双向编码器表示

```
【BERT架构示意图】

输入: “我 爱 [MASK] 学习”
      ↓
  [词嵌入 + 位置编码]
      ↓
  【双向Transformer编码器】
   • 12层(Base) / 24层(Large)
   • 可以“看到”前后所有词
      ↓
输出: [MASK] = “AI” (预测)
```

BERT彻底改变了NLP任务的处理方式：

```python
class BERTModel(nn.Module):
    """BERT模型实现 - 双向编码器"""
    
    def __init__(self, vocab_size, d_model=768, num_layers=12, num_heads=12, 
                 d_ff=3072, max_len=512, num_segments=2):
        super().__init__()
        
        # 三种嵌入
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.segment_embedding = nn.Embedding(num_segments, d_model)
        
        # Transformer编码器层
        self.encoder = TransformerEncoder(num_layers, d_model, num_heads, d_ff)
        
        # 任务特定头
        self.mlm_head = nn.Linear(d_model, vocab_size)  # 掩码语言模型
        self.nsp_head = nn.Linear(d_model, 2)  # 下一句预测
        
    def forward(self, input_ids, segment_ids=None, position_ids=None, attention_mask=None):
        batch_size, seq_len = input_ids.size()
        
        # 位置ID
        if position_ids is None:
            position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        
        # 段落ID
        if segment_ids is None:
            segment_ids = torch.zeros_like(input_ids)
        
        # 三种嵌入相加
        embeddings = (self.token_embedding(input_ids) + 
                     self.position_embedding(position_ids) + 
                     self.segment_embedding(segment_ids))
        
        # 编码器处理
        encoder_output = self.encoder(embeddings, attention_mask)
        
        return encoder_output
    
    def masked_language_model(self, input_ids, masked_positions):
        """掩码语言模型预训练任务"""
        encoder_output = self.forward(input_ids)
        
        # 只预测被掩码的位置
        masked_output = encoder_output[masked_positions]
        predictions = self.mlm_head(masked_output)
        
        return predictions
    
    def next_sentence_prediction(self, input_ids, segment_ids):
        """下一句预测预训练任务"""
        encoder_output = self.forward(input_ids, segment_ids)
        
        # 使用[CLS]标记的表示
        cls_output = encoder_output[:, 0]  # [CLS]位置
        predictions = self.nsp_head(cls_output)
        
        return predictions

# BERT预训练数据准备
class BERTDataProcessor:
    """BERT预训练数据处理"""
    
    def __init__(self, tokenizer, mask_token='[MASK]'):
        self.tokenizer = tokenizer
        self.mask_token = mask_token
    
    def create_masked_lm_data(self, text, mask_prob=0.15):
        """创建掩码语言模型数据"""
        tokens = self.tokenizer.tokenize(text)
        
        # 随机选择15%的token进行掩码
        masked_indices = torch.rand(len(tokens)) < mask_prob
        
        # 掩码策略：
        # 80% -> [MASK]
        # 10% -> 随机词
        # 10% -> 保持原词
        for i, should_mask in enumerate(masked_indices):
            if should_mask:
                rand = torch.rand(1).item()
                if rand < 0.8:
                    tokens[i] = self.mask_token
                elif rand < 0.9:
                    tokens[i] = self.tokenizer.get_random_token()
                # else: keep original token
        
        return tokens, masked_indices
    
    def create_next_sentence_data(self, sentence_a, sentence_b, is_next=True):
        """创建下一句预测数据"""
        if not is_next:
            # 50%的情况下，sentence_b是随机句子
            sentence_b = self.get_random_sentence()
        
        # 构造输入：[CLS] sentence_a [SEP] sentence_b [SEP]
        tokens = ['[CLS]'] + sentence_a + ['[SEP]'] + sentence_b + ['[SEP]']
        segment_ids = [0] * (len(sentence_a) + 2) + [1] * (len(sentence_b) + 1)
        
        return tokens, segment_ids, int(is_next)

# BERT微调示例
class BERTForClassification(nn.Module):
    """BERT文本分类微调"""
    
    def __init__(self, bert_model, num_classes):
        super().__init__()
        self.bert = bert_model
        self.classifier = nn.Linear(bert_model.d_model, num_classes)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, input_ids, attention_mask=None):
        # BERT编码
        encoder_output = self.bert(input_ids, attention_mask=attention_mask)
        
        # 使用[CLS]标记进行分类
        cls_output = encoder_output[:, 0]
        cls_output = self.dropout(cls_output)
        
        # 分类预测
        logits = self.classifier(cls_output)
        
        return logits
```

### 3.2 GPT：生成式预训练Transformer

```
【GPT架构示意图】

输入: “今天天气很”
      ↓
  【单向Transformer解码器】
   • 只能“看到”之前的词
   • 逐个预测下一个词
   • 12-96层（根据模型大小）
      ↓
输出: “好” → “，” → “适合” → “出去”...
       (逐步生成完整句子)
```

GPT专注于文本生成任务：

```python
class GPTModel(nn.Module):
    """GPT模型实现 - 自回归生成器"""
    
    def __init__(self, vocab_size, d_model=768, num_layers=12, num_heads=12, 
                 d_ff=3072, max_len=1024):
        super().__init__()
        
        # 词汇和位置嵌入
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        
        # Transformer解码器层（无交叉注意力）
        self.decoder_blocks = nn.ModuleList([
            GPTBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])
        
        # 层归一化和输出投影
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        
    def forward(self, input_ids, past_key_values=None):
        batch_size, seq_len = input_ids.size()
        
        # 位置ID
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        
        # 嵌入
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(position_ids)
        hidden_states = token_emb + pos_emb
        
        # 因果掩码（下三角矩阵）
        causal_mask = torch.tril(torch.ones(seq_len, seq_len)).bool()
        
        # 通过解码器层
        for block in self.decoder_blocks:
            hidden_states = block(hidden_states, causal_mask)
        
        # 最终层归一化
        hidden_states = self.ln_f(hidden_states)
        
        # 语言模型头
        logits = self.lm_head(hidden_states)
        
        return logits
    
    def generate(self, input_ids, max_length=100, temperature=1.0, 
                 top_k=None, top_p=None, do_sample=True):
        """文本生成方法"""
        self.eval()
        generated = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_length - input_ids.size(1)):
                # 前向传播
                logits = self.forward(generated)
                
                # 获取最后一个时间步的logits
                next_token_logits = logits[:, -1, :] / temperature
                
                # 采样策略
                if top_k is not None:
                    next_token_logits = self.top_k_filtering(next_token_logits, top_k)
                if top_p is not None:
                    next_token_logits = self.top_p_filtering(next_token_logits, top_p)
                
                # 采样下一个token
                if do_sample:
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # 添加到序列
                generated = torch.cat([generated, next_token], dim=1)
                
                # 检查结束条件
                if next_token.item() == self.eos_token_id:
                    break
        
        return generated
    
    def top_k_filtering(self, logits, top_k):
        """Top-K采样"""
        top_k = min(top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = float('-inf')
        return logits
    
    def top_p_filtering(self, logits, top_p):
        """Top-P (nucleus)采样"""
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        
        # 移除累积概率超过top_p的token
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = float('-inf')
        return logits

class GPTBlock(nn.Module):
    """GPT的Transformer块"""
    
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = PositionwiseFeedForward(d_model, d_ff)
        
    def forward(self, x, mask):
        # Pre-LN设计
        attn_output = self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), mask)
        x = x + attn_output
        
        mlp_output = self.mlp(self.ln_2(x))
        x = x + mlp_output
        
        return x
```

### 3.3 BERT vs GPT 深度对比

```python
class ModelComparison:
    """BERT和GPT的详细对比分析"""
    
    def __init__(self):
        self.comparison_table = {
            "架构设计": {
                "BERT": "Encoder-only，双向注意力",
                "GPT": "Decoder-only，单向因果注意力"
            },
            "预训练任务": {
                "BERT": "MLM + NSP（掩码语言模型 + 下一句预测）",
                "GPT": "自回归语言建模（预测下一个词）"
            },
            "注意力方向": {
                "BERT": "双向 - 可以看到前后文",
                "GPT": "单向 - 只能看到之前的文本"
            },
            "主要应用": {
                "BERT": "理解任务（分类、问答、NER）",
                "GPT": "生成任务（文本生成、对话）"
            },
            "微调方式": {
                "BERT": "添加任务特定头，端到端微调",
                "GPT": "Few-shot学习，Prompt Engineering"
            },
            "计算效率": {
                "BERT": "训练时并行，推理时一次处理",
                "GPT": "生成时序列处理，较慢"
            }
        }
    
    def demonstrate_differences(self):
        """演示两种模型的核心差异"""
        
        # BERT的双向上下文
        bert_example = """
        输入：我喜欢吃[MASK]。
        BERT可以看到：我喜欢吃___。（前后文都能看到）
        预测：苹果、米饭、蛋糕等
        """
        
        # GPT的单向生成
        gpt_example = """
        输入：我喜欢吃
        GPT只能看到：我喜欢吃（只能看到之前的内容）
        生成：苹果。它很甜很好吃...
        """
        
        print("BERT示例：", bert_example)
        print("GPT示例：", gpt_example)

# 实际使用场景对比
class UseCaseExamples:
    """使用场景示例"""
    
    def bert_classification_example(self):
        """BERT文本分类示例"""
        return """
        任务：情感分析
        输入：这部电影真的很棒！
        BERT处理：
        1. 双向理解整个句子
        2. [CLS]标记聚合信息
        3. 分类器判断情感
        输出：正面情感（置信度：0.95）
        """
    
    def gpt_generation_example(self):
        """GPT文本生成示例"""
        return """
        任务：故事续写
        输入：从前有一个小女孩
        GPT处理：
        1. 基于前文预测下一个词
        2. 逐词生成连贯文本
        3. 保持风格和逻辑一致
        输出：从前有一个小女孩，她住在森林深处的小屋里...
        """
```

**🤔 思考题2**：如果要构建一个聊天机器人，你会选择BERT还是GPT作为基础模型？为什么？

---

## 第四部分：预训练与微调技术（20分钟）

### 4.1 预训练的重要性

预训练是现代NLP的基石，让我们深入了解这个过程：

```python
class PretrainingFramework:
    """预训练框架实现"""
    
    def __init__(self, model, tokenizer, device='cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
    def bert_pretraining(self, data_loader, epochs=10):
        """BERT预训练流程"""
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        
        for epoch in range(epochs):
            total_loss = 0
            
            for batch in data_loader:
                # 数据准备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                masked_lm_labels = batch['masked_lm_labels'].to(self.device)
                next_sentence_labels = batch['next_sentence_labels'].to(self.device)
                
                # 前向传播
                encoder_output = self.model(input_ids, attention_mask=attention_mask)
                
                # MLM损失
                mlm_logits = self.model.mlm_head(encoder_output)
                mlm_loss = F.cross_entropy(
                    mlm_logits.view(-1, self.model.vocab_size),
                    masked_lm_labels.view(-1),
                    ignore_index=-100
                )
                
                # NSP损失
                cls_output = encoder_output[:, 0]
                nsp_logits = self.model.nsp_head(cls_output)
                nsp_loss = F.cross_entropy(nsp_logits, next_sentence_labels)
                
                # 总损失
                total_loss_batch = mlm_loss + nsp_loss
                
                # 反向传播
                optimizer.zero_grad()
                total_loss_batch.backward()
                optimizer.step()
                
                total_loss += total_loss_batch.item()
            
            print(f"Epoch {epoch+1}, Average Loss: {total_loss/len(data_loader):.4f}")
    
    def gpt_pretraining(self, data_loader, epochs=10):
        """GPT预训练流程"""
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        
        for epoch in range(epochs):
            total_loss = 0
            
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                
                # 自回归训练：预测下一个token
                logits = self.model(input_ids)
                
                # 计算损失（shifted prediction）
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = input_ids[..., 1:].contiguous()
                
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1)
                )
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            print(f"Epoch {epoch+1}, Average Loss: {total_loss/len(data_loader):.4f}")

# 数据预处理
class PretrainingDataProcessor:
    """预训练数据处理器"""
    
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def prepare_bert_data(self, texts):
        """准备BERT预训练数据"""
        processed_data = []
        
        for i in range(0, len(texts), 2):
            if i + 1 < len(texts):
                # 创建句子对
                sentence_a = texts[i]
                sentence_b = texts[i + 1] if random.random() > 0.5 else random.choice(texts)
                is_next = sentence_b == texts[i + 1]
                
                # 编码
                encoding = self.tokenizer(
                    sentence_a, sentence_b,
                    max_length=self.max_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                
                # 创建掩码标签
                input_ids = encoding['input_ids'].squeeze()
                masked_input_ids, masked_labels = self.create_masked_lm_labels(input_ids)
                
                processed_data.append({
                    'input_ids': masked_input_ids,
                    'attention_mask': encoding['attention_mask'].squeeze(),
                    'masked_lm_labels': masked_labels,
                    'next_sentence_labels': torch.tensor(int(is_next))
                })
        
        return processed_data
    
    def create_masked_lm_labels(self, input_ids, mask_prob=0.15):
        """创建掩码语言模型标签"""
        labels = input_ids.clone()
        
        # 随机选择位置进行掩码
        probability_matrix = torch.full(input_ids.shape, mask_prob)
        masked_indices = torch.bernoulli(probability_matrix).bool()
        
        # 不掩码特殊token
        special_tokens = [self.tokenizer.cls_token_id, self.tokenizer.sep_token_id, 
                         self.tokenizer.pad_token_id]
        for token_id in special_tokens:
            masked_indices[input_ids == token_id] = False
        
        # 设置标签（非掩码位置设为-100）
        labels[~masked_indices] = -100
        
        # 应用掩码策略
        indices_replaced = torch.bernoulli(torch.full(input_ids.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.tokenizer.mask_token_id
        
        indices_random = torch.bernoulli(torch.full(input_ids.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), input_ids.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]
        
        return input_ids, labels
```

### 4.2 微调技术详解

微调是将预训练模型适配到特定任务的关键技术：

```python
class FineTuningStrategies:
    """各种微调策略实现"""
    
    def __init__(self, pretrained_model):
        self.pretrained_model = pretrained_model
    
    def full_fine_tuning(self, num_classes, learning_rate=2e-5):
        """全参数微调"""
        # 添加分类头
        classifier = nn.Linear(self.pretrained_model.config.hidden_size, num_classes)
        
        # 所有参数都参与训练
        for param in self.pretrained_model.parameters():
            param.requires_grad = True
        
        # 使用较小的学习率
        optimizer = torch.optim.AdamW([
            {'params': self.pretrained_model.parameters(), 'lr': learning_rate},
            {'params': classifier.parameters(), 'lr': learning_rate * 10}
        ])
        
        return classifier, optimizer
    
    def feature_extraction(self, num_classes):
        """特征提取（冻结预训练参数）"""
        # 冻结预训练模型参数
        for param in self.pretrained_model.parameters():
            param.requires_grad = False
        
        # 只训练分类头
        classifier = nn.Linear(self.pretrained_model.config.hidden_size, num_classes)
        optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-3)
        
        return classifier, optimizer
    
    def gradual_unfreezing(self, num_classes, num_layers_to_unfreeze=3):
        """渐进式解冻"""
        classifier = nn.Linear(self.pretrained_model.config.hidden_size, num_classes)
        
        # 先冻结所有层
        for param in self.pretrained_model.parameters():
            param.requires_grad = False
        
        # 只解冻最后几层
        layers = list(self.pretrained_model.encoder.layer)
        for layer in layers[-num_layers_to_unfreeze:]:
            for param in layer.parameters():
                param.requires_grad = True
        
        # 分层学习率
        optimizer = torch.optim.AdamW([
            {'params': layers[-num_layers_to_unfreeze:][0].parameters(), 'lr': 1e-5},
            {'params': layers[-num_layers_to_unfreeze:][1:], 'lr': 2e-5},
            {'params': classifier.parameters(), 'lr': 1e-3}
        ])
        
        return classifier, optimizer
    
    def adapter_tuning(self, num_classes, adapter_size=64):
        """适配器微调（参数高效）"""
        
        class Adapter(nn.Module):
            def __init__(self, hidden_size, adapter_size):
                super().__init__()
                self.down_project = nn.Linear(hidden_size, adapter_size)
                self.up_project = nn.Linear(adapter_size, hidden_size)
                self.activation = nn.ReLU()
                
            def forward(self, x):
                return self.up_project(self.activation(self.down_project(x)))
        
        # 在每个Transformer层添加适配器
        for layer in self.pretrained_model.encoder.layer:
            adapter = Adapter(self.pretrained_model.config.hidden_size, adapter_size)
            layer.adapter = adapter
            
            # 修改前向传播以包含适配器
            original_forward = layer.forward
            def new_forward(self, hidden_states, attention_mask=None):
                output = original_forward(hidden_states, attention_mask)
                if hasattr(self, 'adapter'):
                    output = output + self.adapter(output)
                return output
            layer.forward = new_forward.__get__(layer, layer.__class__)
        
        # 只训练适配器和分类头
        classifier = nn.Linear(self.pretrained_model.config.hidden_size, num_classes)
        trainable_params = list(classifier.parameters())
        
        for layer in self.pretrained_model.encoder.layer:
            if hasattr(layer, 'adapter'):
                trainable_params.extend(layer.adapter.parameters())
        
        optimizer = torch.optim.AdamW(trainable_params, lr=1e-3)
        
        return classifier, optimizer

# 微调训练循环
class FineTuningTrainer:
    """微调训练器"""
    
    def __init__(self, model, classifier, optimizer, device='cuda'):
        self.model = model
        self.classifier = classifier
        self.optimizer = optimizer
        self.device = device
    
    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        self.classifier.train()
        
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # 前向传播
            outputs = self.model(input_ids, attention_mask=attention_mask)
            
            # 获取[CLS]表示
            cls_output = outputs.last_hidden_state[:, 0]  # [CLS] token
            
            # 分类预测
            logits = self.classifier(cls_output)
            
            # 计算损失
            loss = F.cross_entropy(logits, labels)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_predictions += labels.size(0)
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct_predictions / total_predictions
        
        return avg_loss, accuracy
    
    def evaluate(self, eval_loader):
        """评估模型"""
        self.model.eval()
        self.classifier.eval()
        
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask=attention_mask)
                cls_output = outputs.last_hidden_state[:, 0]
                logits = self.classifier(cls_output)
                
                loss = F.cross_entropy(logits, labels)
                
                total_loss += loss.item()
                predictions = torch.argmax(logits, dim=1)
                correct_predictions += (predictions == labels).sum().item()
                total_predictions += labels.size(0)
        
        avg_loss = total_loss / len(eval_loader)
        accuracy = correct_predictions / total_predictions
        
        return avg_loss, accuracy
```

**🎯 实践环节2**：选择一个简单的分类数据集，使用上面的代码实现BERT微调。

---

## 第五部分：HuggingFace Transformers实战（15分钟）

### 5.1 HuggingFace生态系统简介

HuggingFace已成为NLP领域的标准工具库：

```python
# HuggingFace - AI界的“应用商店”
"""
🚀 什么是HuggingFace？
想象一个手机应用商店，但是专门放的是AI模型！

📱 就像手机App Store:
  • 想要什么功能就下载什么App
  • 不用自己开发，直接使用

🤖 HuggingFace也一样:
  • 想要情感分析？直接用BERT
  • 想要文本生成？直接用GPT
  • 想要翻译？有特专的翻译模型
"""

# 简单安装：
pip install transformers

class SimpleHuggingFace:
    """
    HuggingFace 简单使用指南
    就像使用手机应用一样简单！
    """
    
    def __init__(self):
        print("🎉 欢迎来到AI模型应用商店！")
        self.popular_models = {
            "📚 阅读理解": "BERT - 擅长理解文本",
            "📝 写作创作": "GPT - 擅长生成文本",
            "🗺️ 语言翻译": "T5 - 多语言翻译大师",
            "📷 图片理解": "CLIP - 图文结合理解"
        }
    
    def one_line_ai(self, task_type, text):
        """
        一行代码使用AI！
        就像打开手机应用一样简单
        """
        from transformers import pipeline
        
        print(f"📱 正在打开{task_type}AI应用...")
        
        # 一行代码创建AI应用
        ai_app = pipeline(task_type)
        
        print(f"✨ AI正在处理: {text}")
        result = ai_app(text)
        
        print(f"🎆 AI结果: {result}")
        return result
    
    def quick_inference(self, text="Hello, world!", model_name="bert-base-uncased"):
        """快速推理示例"""
        tokenizer, model = self.load_pretrained_model(model_name)
        
        # 编码文本
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        
        # 模型推理
        with torch.no_grad():
            outputs = model(**inputs)
        
        # 获取表示
        last_hidden_states = outputs.last_hidden_state
        pooled_output = outputs.pooler_output if hasattr(outputs, 'pooler_output') else None
        
        print(f"Input: {text}")
        print(f"Hidden states shape: {last_hidden_states.shape}")
        if pooled_output is not None:
            print(f"Pooled output shape: {pooled_output.shape}")
        
        return outputs

# 使用Pipeline进行快速任务
class HuggingFacePipelines:
    """HuggingFace Pipeline演示"""
    
    def __init__(self):
        self.pipelines = {}
    
    def sentiment_analysis(self):
        """情感分析pipeline"""
        if 'sentiment' not in self.pipelines:
            self.pipelines['sentiment'] = pipeline("sentiment-analysis")
        
        texts = [
            "I love this movie!",
            "This is terrible.",
            "Not sure how I feel about this."
        ]
        
        results = self.pipelines['sentiment'](texts)
        
        for text, result in zip(texts, results):
            print(f"Text: {text}")
            print(f"Sentiment: {result['label']}, Score: {result['score']:.4f}\n")
        
        return results
    
    def text_generation(self):
        """文本生成pipeline"""
        if 'generation' not in self.pipelines:
            self.pipelines['generation'] = pipeline("text-generation", model="gpt2")
        
        prompt = "The future of artificial intelligence is"
        
        generated = self.pipelines['generation'](
            prompt,
            max_length=100,
            num_return_sequences=2,
            temperature=0.8,
            pad_token_id=50256
        )
        
        print(f"Prompt: {prompt}")
        for i, result in enumerate(generated):
            print(f"Generation {i+1}: {result['generated_text']}\n")
        
        return generated
    
    def question_answering(self):
        """问答pipeline"""
        if 'qa' not in self.pipelines:
            self.pipelines['qa'] = pipeline("question-answering")
        
        context = """
        Transformers are a type of neural network architecture that has revolutionized 
        natural language processing. They were introduced in the paper "Attention Is All You Need" 
        by Vaswani et al. in 2017. The key innovation of transformers is the self-attention 
        mechanism, which allows the model to weigh the importance of different words in a sequence.
        """
        
        questions = [
            "What are transformers?",
            "When were transformers introduced?",
            "What is the key innovation of transformers?"
        ]
        
        for question in questions:
            result = self.pipelines['qa'](question=question, context=context)
            print(f"Question: {question}")
            print(f"Answer: {result['answer']}")
            print(f"Confidence: {result['score']:.4f}\n")
    
    def named_entity_recognition(self):
        """命名实体识别pipeline"""
        if 'ner' not in self.pipelines:
            self.pipelines['ner'] = pipeline("ner", aggregation_strategy="simple")
        
        text = "Apple Inc. was founded by Steve Jobs in Cupertino, California."
        
        entities = self.pipelines['ner'](text)
        
        print(f"Text: {text}")
        print("Entities:")
        for entity in entities:
            print(f"  {entity['word']}: {entity['entity_group']} (confidence: {entity['score']:.4f})")

# 自定义微调
class CustomFineTuning:
    """自定义微调示例"""
    
    def __init__(self, model_name="bert-base-uncased", num_labels=2):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )
    
    def prepare_data(self, texts, labels, max_length=128):
        """准备训练数据"""
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )
        
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels
            
            def __getitem__(self, idx):
                item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
                item['labels'] = torch.tensor(self.labels[idx])
                return item
            
            def __len__(self):
                return len(self.labels)
        
        return Dataset(encodings, labels)
    
    def fine_tune(self, train_dataset, eval_dataset=None, output_dir="./results"):
        """执行微调"""
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=64,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            evaluation_strategy="epoch" if eval_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=True if eval_dataset else False,
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
        )
        
        # 开始训练
        trainer.train()
        
        # 保存模型
        trainer.save_model()
        
        return trainer

# 实际使用示例
def practical_examples():
    """实际使用示例"""
    
    # 1. 快速情感分析
    sentiment_pipeline = pipeline("sentiment-analysis")
    result = sentiment_pipeline("I love studying AI!")
    print("Sentiment:", result)
    
    # 2. 文本摘要
    summarizer = pipeline("summarization")
    text = """
    The Transformer architecture has revolutionized the field of natural language processing.
    It introduced the concept of self-attention, which allows models to weigh the importance
    of different words in a sequence. This has led to breakthrough models like BERT and GPT,
    which have achieved state-of-the-art results on many NLP tasks.
    """
    summary = summarizer(text, max_length=50, min_length=10)
    print("Summary:", summary[0]['summary_text'])
    
    # 3. 多语言支持
    classifier = pipeline("text-classification", model="nlptown/bert-base-multilingual-uncased-sentiment")
    results = classifier(["I love this!", "Je déteste ça!", "我喜欢这个！"])
    for result in results:
        print(f"Label: {result['label']}, Score: {result['score']:.4f}")
```

### 5.2 模型保存和部署

```python
class ModelDeployment:
    """模型部署示例"""
    
    def save_model(self, model, tokenizer, save_directory):
        """保存模型和tokenizer"""
        model.save_pretrained(save_directory)
        tokenizer.save_pretrained(save_directory)
        print(f"Model saved to {save_directory}")
    
    def load_model(self, save_directory):
        """加载保存的模型"""
        tokenizer = AutoTokenizer.from_pretrained(save_directory)
        model = AutoModel.from_pretrained(save_directory)
        print(f"Model loaded from {save_directory}")
        return tokenizer, model
    
    def create_inference_api(self, model_directory):
        """创建推理API"""
        from flask import Flask, request, jsonify
        
        app = Flask(__name__)
        
        # 加载模型
        tokenizer, model = self.load_model(model_directory)
        classifier = pipeline("text-classification", 
                            model=model, tokenizer=tokenizer)
        
        @app.route('/predict', methods=['POST'])
        def predict():
            data = request.json
            text = data.get('text', '')
            
            result = classifier(text)
            
            return jsonify({
                'text': text,
                'prediction': result[0]['label'],
                'confidence': result[0]['score']
            })
        
        return app
```

**🎯 实践环节3**：使用HuggingFace Pipeline完成一个情感分析任务。

---

## 第六部分：现代AI应用案例（20分钟）

### 6.1 大语言模型原理深入

让我们深入了解ChatGPT等大语言模型的工作原理：

```python
class ChatGPTMystery:
    """
    解密ChatGPT等大模型的工作原理
    用高中生能理解的方式解释
    """
    
    def __init__(self):
        print("🤖 揭开ChatGPT的神秘面纱")
        self.model_generations = {
            "GPT-1 (2018)": "📚 就像一个刚学会读书的小学生",
            "GPT-2 (2019)": "🎓 像一个初中生，能写出连贯的文章",
            "GPT-3 (2020)": "🎨 像一个高中生，能多才多艺",
            "GPT-4 (2023)": "🧠 像一个大学生，能理解图片和复杂推理"
        }
        
        self.creativity_settings = {
            "📋 保守模式": "0.1 - 像一个谨慎的学生，答案很标准",
            "⚖️ 平衡模式": "0.7 - 像一个正常的人，有点创意",
            "🎨 创意模式": "1.2 - 像一个艺术家，回答很有想象力"
        }
    
    def understanding_emergent_abilities(self):
        """理解涌现能力"""
        emergent_abilities = {
            "Few-shot Learning": {
                "definition": "无需微调，仅通过示例就能学会新任务",
                "example": """
                Input: Translate to French:
                English: Hello → French: Bonjour
                English: Thank you → French: Merci
                English: Goodbye → French: Au revoir
                
                English: Good morning → French: ?
                Output: Bonjour (模型理解了翻译模式)
                """
            },
            
            "Chain-of-Thought": {
                "definition": "逐步推理，类似人类思考过程",
                "example": """
                Question: A store has 15 apples. They sell 7 and buy 12 more. How many do they have?
                
                Let me think step by step:
                1. Started with: 15 apples
                2. Sold: 7 apples, so 15 - 7 = 8 apples left
                3. Bought: 12 more apples, so 8 + 12 = 20 apples
                Answer: 20 apples
                """
            },
            
            "In-Context Learning": {
                "definition": "在对话中学习新信息和规则",
                "example": "用户教模型新词汇或概念，模型立即学会并在后续对话中使用"
            }
        }
        
        return emergent_abilities
    
    def demonstrate_scaling_laws(self):
        """演示缩放定律"""
        scaling_insights = """
        模型缩放的三个维度：
        1. 参数数量 (N): 更多参数 → 更强记忆和推理能力
        2. 数据规模 (D): 更多数据 → 更丰富的知识和模式
        3. 计算量 (C): 更多计算 → 更好的训练效果
        
        关键发现：
        - 10x参数增长 → 约2x性能提升
        - 能力不是线性增长，存在"相变"现象
        - 某些能力只在特定规模以上才出现
        
        GPT系列演进：
        GPT-1 (117M) → 语言建模基础
        GPT-2 (1.5B) → 连贯文本生成
        GPT-3 (175B) → Few-shot learning
        GPT-4 (推测1.7T) → 多模态理解
        """
        
        return scaling_insights

class PromptEngineering:
    """Prompt工程技巧"""
    
    def __init__(self):
        self.techniques = {}
    
    def zero_shot_prompting(self, task, input_text):
        """零样本提示"""
        prompts = {
            "classification": f"Classify the sentiment of this text as positive, negative, or neutral: {input_text}",
            "translation": f"Translate this to French: {input_text}",
            "summarization": f"Summarize this text in one sentence: {input_text}"
        }
        return prompts.get(task, f"Process this text: {input_text}")
    
    def few_shot_prompting(self, task, examples, input_text):
        """少样本提示"""
        if task == "classification":
            prompt = """
Classify the sentiment:

Text: "I love this movie!"
Sentiment: Positive

Text: "This is terrible."
Sentiment: Negative

Text: "It's okay, nothing special."
Sentiment: Neutral

Text: "{input_text}"
Sentiment:""".format(input_text=input_text)
        
        elif task == "translation":
            prompt = """
English to French translation:

English: Hello
French: Bonjour

English: Thank you
French: Merci

English: {input_text}
French:""".format(input_text=input_text)
        
        return prompt
    
    def chain_of_thought_prompting(self, problem):
        """思维链提示"""
        prompt = f"""
Let's solve this step by step:

Problem: {problem}

Step 1: [Identify what we know]
Step 2: [Identify what we need to find]
Step 3: [Apply relevant formulas/rules]
Step 4: [Calculate the result]
Step 5: [Verify the answer]

Solution:"""
        return prompt
    
    def role_based_prompting(self, role, task, input_text):
        """角色扮演提示"""
        roles = {
            "teacher": "You are an experienced teacher. Explain this concept clearly and patiently:",
            "scientist": "You are a research scientist. Analyze this data objectively and precisely:",
            "writer": "You are a creative writer. Craft an engaging story around this theme:",
            "programmer": "You are an expert programmer. Write clean, efficient code for this problem:"
        }
        
        prompt = f"{roles.get(role, 'You are a helpful assistant.')} {input_text}"
        return prompt

# 实际应用案例
class TransformerApplications:
    """Transformer在各领域的应用"""
    
    def __init__(self):
        self.applications = self.load_applications()
    
    def load_applications(self):
        """加载应用案例"""
        return {
            "搜索引擎": {
                "技术": "BERT用于理解搜索意图",
                "原理": "双向编码理解查询和文档语义",
                "案例": "Google搜索使用BERT改善10%的查询理解"
            },
            
            "机器翻译": {
                "技术": "Transformer Seq2Seq模型",
                "原理": "编码器理解源语言，解码器生成目标语言",
                "案例": "Google Translate, DeepL"
            },
            
            "代码生成": {
                "技术": "GPT类模型在代码数据上训练",
                "原理": "将编程语言视为特殊的自然语言",
                "案例": "GitHub Copilot, CodeT5"
            },
            
            "对话系统": {
                "技术": "大规模生成式Transformer",
                "原理": "自回归生成 + 强化学习人类反馈(RLHF)",
                "案例": "ChatGPT, Claude, Bard"
            },
            
            "内容创作": {
                "技术": "文本生成 + 多模态Transformer",
                "原理": "理解创作意图，生成相应内容",
                "案例": "文章写作、诗歌创作、剧本生成"
            }
        }
    
    def demonstrate_application(self, app_name):
        """演示特定应用"""
        if app_name in self.applications:
            app = self.applications[app_name]
            print(f"应用：{app_name}")
            print(f"技术：{app['技术']}")
            print(f"原理：{app['原理']}")
            print(f"案例：{app['案例']}")
        else:
            print(f"未找到应用：{app_name}")

# 项目实战示例
class PracticalProjects:
    """实际项目案例"""
    
    def text_classification_project(self):
        """文本分类项目"""
        project_code = """
# 新闻分类项目
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from datasets import Dataset
import pandas as pd

class NewsClassifier:
    def __init__(self):
        self.model_name = "bert-base-uncased"
        self.classifier = None
        
    def prepare_data(self, csv_file):
        # 加载数据
        df = pd.read_csv(csv_file)
        
        # 创建数据集
        dataset = Dataset.from_pandas(df)
        
        return dataset
    
    def train_classifier(self, train_data, categories):
        # 使用预训练模型微调
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, 
            num_labels=len(categories)
        )
        
        # 训练代码...
        
    def classify_news(self, text):
        if not self.classifier:
            self.classifier = pipeline("text-classification", 
                                     model=self.model_name)
        
        result = self.classifier(text)
        return result[0]['label'], result[0]['score']

# 使用示例
classifier = NewsClassifier()
category, confidence = classifier.classify_news(
    "The stock market reached new highs today..."
)
print(f"Category: {category}, Confidence: {confidence:.4f}")
        """
        return project_code
    
    def chatbot_project(self):
        """聊天机器人项目"""
        project_code = """
# 简单聊天机器人
from transformers import pipeline, Conversation

class SimpleChatbot:
    def __init__(self, model_name="microsoft/DialoGPT-medium"):
        self.generator = pipeline("conversational", model=model_name)
        self.conversation = Conversation()
    
    def chat(self, user_input):
        # 添加用户输入
        self.conversation.add_user_input(user_input)
        
        # 生成回复
        self.conversation = self.generator(self.conversation)
        
        # 获取最新回复
        return self.conversation.generated_responses[-1]
    
    def reset_conversation(self):
        self.conversation = Conversation()

# 使用示例
bot = SimpleChatbot()
while True:
    user_input = input("You: ")
    if user_input.lower() in ['quit', 'exit', 'bye']:
        break
    
    response = bot.chat(user_input)
    print(f"Bot: {response}")
        """
        return project_code
```

### 6.2 最新发展趋势

```python
class FutureTrends:
    """AI发展趋势分析"""
    
    def __init__(self):
        self.trends = self.load_trends()
    
    def load_trends(self):
        """加载最新趋势"""
        return {
            "模型架构创新": {
                "趋势": ["稀疏专家模型(MoE)", "检索增强生成(RAG)", "多模态融合"],
                "意义": "提高效率，扩展能力边界",
                "代表": "PaLM, Flamingo, DALL-E 2"
            },
            
            "训练方法进步": {
                "趋势": ["指令微调", "强化学习人类反馈", "少样本学习"],
                "意义": "让AI更好理解人类意图",
                "代表": "InstructGPT, ChatGPT"
            },
            
            "应用领域扩展": {
                "趋势": ["科学研究", "教育个性化", "创意设计"],
                "意义": "AI成为各行业的通用工具",
                "代表": "AlphaFold, Khan Academy AI, GitHub Copilot"
            },
            
            "技术民主化": {
                "趋势": ["开源大模型", "低代码平台", "API服务"],
                "意义": "降低AI使用门槛",
                "代表": "HuggingFace, OpenAI API, Google Colab"
            }
        }
    
    def analyze_impact(self):
        """分析社会影响"""
        impacts = """
        积极影响：
        1. 生产力革命：自动化创作、编程、分析
        2. 教育普及：个性化学习助手
        3. 科研加速：假设生成、文献分析
        4. 创意激发：艺术创作、设计灵感
        
        挑战与思考：
        1. 就业影响：某些工作可能被自动化
        2. 信息真实性：深度伪造、幻觉问题
        3. 数据隐私：大规模数据收集使用
        4. 算法偏见：训练数据中的偏见传播
        
        应对策略：
        1. 技能重塑：学习与AI协作
        2. 批判思维：验证AI生成内容
        3. 伦理框架：负责任的AI开发
        4. 持续学习：跟上技术发展步伐
        """
        return impacts

class NextGenerationAI:
    """下一代AI技术展望"""
    
    def artificial_general_intelligence(self):
        """通用人工智能展望"""
        agi_roadmap = """
        AGI发展路径：
        
        当前阶段 (2024)：
        - 大语言模型：文本理解和生成
        - 多模态模型：文本、图像、音频融合
        - 专业领域AI：在特定任务上超越人类
        
        近期目标 (2025-2030)：
        - 更强的推理能力
        - 更好的常识理解
        - 跨领域知识迁移
        - 持续学习能力
        
        长期愿景 (2030+)：
        - 接近人类的通用智能
        - 自主学习和适应
        - 创造性问题解决
        - 伦理和价值观对齐
        
        技术路径：
        1. 模型规模继续扩大
        2. 架构创新突破
        3. 训练方法改进
        4. 多模态深度融合
        5. 具身智能发展
        """
        return agi_roadmap
    
    def future_research_directions(self):
        """未来研究方向"""
        directions = [
            "神经符号结合：融合神经网络和符号推理",
            "因果推理：理解因果关系而非仅仅相关性",
            "元学习：学会如何学习",
            "可解释AI：让AI决策过程透明化",
            "安全对齐：确保AI系统与人类价值观一致",
            "量子机器学习：利用量子计算加速AI",
            "脑机接口：直接的神经信号处理",
            "自主AI代理：能够独立完成复杂任务的AI系统"
        ]
        return directions
```

**🤔 思考题3**：你认为Transformer技术在未来5年内会在哪些新领域产生重大突破？

---

## 第七部分：课堂互动与总结（5分钟）

### 7.1 知识点回顾

让我们快速回顾本课的核心内容：

```python
class LessonSummary:
    """课程总结"""
    
    def __init__(self):
        self.key_points = {
            "架构理解": [
                "Transformer = Encoder + Decoder",
                "三种注意力：自注意力、掩码自注意力、交叉注意力",
                "残差连接 + 层归一化的重要性"
            ],
            
            "模型对比": [
                "BERT：双向编码，理解任务",
                "GPT：单向生成，创作任务", 
                "预训练 + 微调的范式"
            ],
            
            "实际应用": [
                "HuggingFace生态系统",
                "Pipeline快速使用",
                "自定义微调方法"
            ],
            
            "前沿发展": [
                "大语言模型原理",
                "Prompt Engineering技巧",
                "未来发展趋势"
            ]
        }
    
    def generate_quiz(self):
        """生成课后小测验"""
        quiz = [
            {
                "question": "Transformer Decoder中的掩码自注意力有什么作用？",
                "options": [
                    "A. 提高计算效率",
                    "B. 防止看到未来信息",
                    "C. 减少参数数量",
                    "D. 增强模型表达能力"
                ],
                "answer": "B",
                "explanation": "掩码自注意力确保生成过程中每个位置只能看到之前的信息，不能'偷看'未来的词汇。"
            },
            
            {
                "question": "BERT和GPT的主要区别是什么？",
                "options": [
                    "A. 参数数量不同",
                    "B. 注意力机制方向不同",
                    "C. 训练数据不同",
                    "D. 优化器不同"
                ],
                "answer": "B",
                "explanation": "BERT使用双向注意力可以看到前后文，GPT使用单向注意力只能看到之前的内容。"
            },
            
            {
                "question": "预训练的主要目的是什么？",
                "options": [
                    "A. 减少模型大小",
                    "B. 提高训练速度",
                    "C. 学习通用语言表示",
                    "D. 降低计算成本"
                ],
                "answer": "C",
                "explanation": "预训练让模型在大规模无标注数据上学习通用的语言表示，为下游任务提供良好的初始化。"
            }
        ]
        return quiz

# 课后实践建议
class PracticeRecommendations:
    """实践建议"""
    
    def beginner_projects(self):
        """初级项目"""
        return [
            "使用HuggingFace Pipeline完成情感分析",
            "尝试不同的Prompt Engineering技巧",
            "对比BERT和GPT在不同任务上的表现",
            "实现一个简单的文本分类器"
        ]
    
    def intermediate_projects(self):
        """中级项目"""
        return [
            "从零实现一个小型Transformer模型",
            "在自定义数据集上微调BERT",
            "构建一个问答系统",
            "实现文本摘要功能"
        ]
    
    def advanced_projects(self):
        """高级项目"""
        return [
            "研究最新的Transformer变体",
            "实现多模态Transformer",
            "优化模型推理速度",
            "探索模型可解释性方法"
        ]

# 学习资源推荐
class LearningResources:
    """学习资源"""
    
    def __init__(self):
        self.resources = {
            "论文": [
                "Attention Is All You Need (原始Transformer论文)",
                "BERT: Pre-training of Deep Bidirectional Transformers",
                "Language Models are Unsupervised Multitask Learners (GPT-2)",
                "Language Models are Few-Shot Learners (GPT-3)"
            ],
            
            "教程": [
                "The Illustrated Transformer (Jay Alammar)",
                "HuggingFace Transformers文档",
                "CS224N Stanford NLP课程",
                "Fast.ai NLP课程"
            ],
            
            "实践平台": [
                "Google Colab (免费GPU)",
                "HuggingFace Spaces (模型演示)",
                "Kaggle (竞赛数据)",
                "Papers With Code (论文实现)"
            ],
            
            "社区": [
                "HuggingFace社区",
                "Reddit r/MachineLearning",
                "Twitter AI研究者",
                "GitHub开源项目"
            ]
        }
```

### 7.2 课后作业

**基础作业**：
1. 使用HuggingFace Pipeline完成一个文本分类任务
2. 尝试3种不同的Prompt Engineering技巧
3. 对比BERT和GPT在文本生成任务上的差异

**进阶作业**：
1. 实现一个简化版的Transformer Block
2. 在小规模数据集上微调一个预训练模型
3. 分析一个你感兴趣的Transformer应用案例

**创新作业**：
1. 设计一个基于Transformer的创新应用方案
2. 研究一篇最新的Transformer相关论文并做总结
3. 思考Transformer技术对你未来学习/工作的影响

---

## 课程结语

通过本课程的学习，我们深入理解了Transformer架构的完整设计思想，掌握了BERT和GPT两大主流模型的原理差异，学会了使用HuggingFace进行实际开发，并展望了AI技术的未来发展趋势。

Transformer不仅是一个技术突破，更是AI发展史上的重要里程碑。它开启了预训练大模型的时代，让我们距离通用人工智能更近了一步。

记住：**理解原理、掌握工具、关注前沿、思考影响** - 这是学习AI技术的四个层次。希望大家能够在实践中不断深化理解，在探索中发现AI的无限可能！

---

**下课预告**：下节课我们将学习《AI模型实战应用》，重点关注如何使用API调用各种AI服务，以及Prompt Engineering的高级技巧。

**课程评价**：请大家为本节课打分并提出改进建议，你们的反馈是我们不断优化课程的动力！

**最后的思考**：在AI快速发展的时代，我们既要拥抱技术带来的便利，也要思考如何负责任地使用这些强大的工具。AI的未来，需要我们每个人的参与和思考。

---

*本课件内容丰富，建议配合实际代码操作和小组讨论，确保理论与实践相结合。如有任何疑问，欢迎随时提问！*