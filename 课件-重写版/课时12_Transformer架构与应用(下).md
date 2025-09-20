# 课时12：Transformer架构与应用(下)（重写草稿，待审）

## 学习目标（Learning Objectives）
- 掌握Transformer完整架构（编码器-解码器）
- 理解BERT和GPT的不同设计理念
- 学会Transformer在各领域的应用
- 了解现代大语言模型的发展脉络
- 能够分析不同Transformer变体的特点

## 第一部分：完整的Transformer架构

### 1.1 编码器-解码器结构

完整的Transformer包含编码器和解码器两部分：

```python
import numpy as np

def transformer_architecture_overview():
    """Transformer完整架构概览"""
    
    print("=== Transformer完整架构 ===")
    print()
    print("编码器 (Encoder):")
    print("├── 输入嵌入 + 位置编码")
    print("├── N × 编码器层")
    print("│   ├── 多头自注意力")
    print("│   ├── 残差连接 + Layer Norm")
    print("│   ├── 前馈网络")
    print("│   └── 残差连接 + Layer Norm")
    print("└── 输出表示")
    print()
    print("解码器 (Decoder):")
    print("├── 输出嵌入 + 位置编码")
    print("├── N × 解码器层")
    print("│   ├── 掩码多头自注意力")
    print("│   ├── 残差连接 + Layer Norm")
    print("│   ├── 编码器-解码器注意力")
    print("│   ├── 残差连接 + Layer Norm")
    print("│   ├── 前馈网络")
    print("│   └── 残差连接 + Layer Norm")
    print("└── 线性层 + Softmax")
    print()
    print("关键特点:")
    print("- 编码器：理解输入序列")
    print("- 解码器：生成输出序列")
    print("- 交叉注意力：解码器关注编码器的输出")
    print("- 掩码机制：防止解码器看到未来信息")

transformer_architecture_overview()
```

### 1.2 掩码机制（Masking）

解码器使用掩码防止看到未来的信息：

```python
def masking_mechanism_demo():
    """掩码机制演示"""
    
    print("\n=== 掩码机制 ===")
    
    # 示例：翻译任务
    source = ["I", "love", "AI"]
    target = ["我", "喜欢", "人工智能"]
    
    print("机器翻译示例:")
    print(f"源语言: {' '.join(source)}")
    print(f"目标语言: {' '.join(target)}")
    print()
    
    # 创建因果掩码（下三角矩阵）
    seq_len = len(target)
    causal_mask = np.tril(np.ones((seq_len, seq_len)))
    
    print("因果掩码矩阵:")
    print("(1表示可以看到，0表示被掩码)")
    print("   ", end="")
    for word in target:
        print(f"{word:>6}", end="")
    print()
    
    for i, word in enumerate(target):
        print(f"{word:>3}", end="")
        for j in range(seq_len):
            print(f"{int(causal_mask[i, j]):>6}", end="")
        print()
    
    print()
    print("掩码的作用:")
    print("- 训练时：防止模型作弊（看到答案）")
    print("- 推理时：确保自回归生成的正确性")
    print("- 并行训练：所有位置可以同时计算")
    
    # 应用掩码到注意力分数
    def apply_mask(attention_scores, mask):
        """应用掩码到注意力分数"""
        masked_scores = attention_scores.copy()
        masked_scores[mask == 0] = -np.inf
        return masked_scores
    
    # 示例注意力分数
    np.random.seed(42)
    attention_scores = np.random.randn(seq_len, seq_len)
    
    print("\n原始注意力分数:")
    print(attention_scores)
    
    masked_scores = apply_mask(attention_scores, causal_mask)
    print("\n应用掩码后:")
    print(masked_scores)

masking_mechanism_demo()
```

## 第二部分：BERT vs GPT - 两种预训练范式

### 2.1 BERT：双向编码器表示

BERT使用掩码语言模型进行预训练：

```python
def bert_architecture():
    """BERT架构和预训练任务"""
    
    print("\n=== BERT (Bidirectional Encoder Representations from Transformers) ===")
    print()
    print("架构特点:")
    print("- 只使用Transformer编码器")
    print("- 双向注意力：能看到上下文的所有信息")
    print("- 深度双向表示：每个词都能看到左右两边的词")
    print()
    
    # MLM任务演示
    print("预训练任务1: 掩码语言模型 (MLM)")
    original_sentence = "The cat sat on the mat"
    masked_sentence = "The [MASK] sat on the [MASK]"
    
    print(f"原句: {original_sentence}")
    print(f"掩码: {masked_sentence}")
    print("任务: 预测被掩码的词")
    print()
    
    # NSP任务演示
    print("预训练任务2: 下一句预测 (NSP)")
    sentence_a = "The weather is nice today."
    sentence_b1 = "Let's go for a walk."  # 真实下一句
    sentence_b2 = "I like pizza."         # 随机句子
    
    print(f"句子A: {sentence_a}")
    print(f"句子B1: {sentence_b1} (IsNext)")
    print(f"句子B2: {sentence_b2} (NotNext)")
    print("任务: 判断B是否是A的下一句")
    print()
    
    print("BERT的优势:")
    print("- 理解能力强：双向上下文")
    print("- 适合理解任务：分类、问答、NER等")
    print("- 预训练充分：大规模无标注数据")
    
    print("\nBERT的应用:")
    print("- 文本分类")
    print("- 命名实体识别")
    print("- 问答系统")
    print("- 语义相似度")

bert_architecture()
```

### 2.2 GPT：生成式预训练

GPT使用自回归语言模型进行预训练：

```python
def gpt_architecture():
    """GPT架构和预训练任务"""
    
    print("\n=== GPT (Generative Pre-trained Transformer) ===")
    print()
    print("架构特点:")
    print("- 只使用Transformer解码器")
    print("- 单向注意力：只能看到前面的信息")
    print("- 自回归生成：逐个生成下一个词")
    print()
    
    # 自回归生成演示
    print("预训练任务: 自回归语言建模")
    text = "The quick brown fox jumps over the lazy dog"
    words = text.split()
    
    print("训练过程:")
    for i in range(1, len(words) + 1):
        context = " ".join(words[:i-1]) if i > 1 else "[START]"
        target = words[i-1] if i <= len(words) else "[END]"
        print(f"输入: '{context}' → 预测: '{target}'")
    
    print()
    print("生成过程:")
    prompt = "The weather is"
    generated = ["nice", "today", "for", "a", "walk"]
    
    current_text = prompt
    print(f"初始提示: {current_text}")
    
    for word in generated:
        print(f"输入: '{current_text}' → 生成: '{word}'")
        current_text += " " + word
    
    print(f"最终结果: {current_text}")
    print()
    
    print("GPT的优势:")
    print("- 生成能力强：自然流畅的文本")
    print("- 适合生成任务：写作、对话、代码等")
    print("- 零样本学习：无需微调即可完成任务")
    
    print("\nGPT的应用:")
    print("- 文本生成")
    print("- 对话系统")
    print("- 代码生成")
    print("- 创意写作")

gpt_architecture()
```

### 2.3 BERT vs GPT 对比

```python
def bert_vs_gpt_comparison():
    """BERT和GPT的详细对比"""
    
    print("\n=== BERT vs GPT 对比 ===")
    
    comparison = {
        "架构": {
            "BERT": "编码器 (Encoder-only)",
            "GPT": "解码器 (Decoder-only)"
        },
        "注意力": {
            "BERT": "双向 (Bidirectional)",
            "GPT": "单向 (Unidirectional)"
        },
        "预训练任务": {
            "BERT": "MLM + NSP",
            "GPT": "自回归语言建模"
        },
        "擅长任务": {
            "BERT": "理解类任务 (分类、问答)",
            "GPT": "生成类任务 (写作、对话)"
        },
        "输入处理": {
            "BERT": "完整句子",
            "GPT": "从左到右序列"
        },
        "推理方式": {
            "BERT": "并行处理所有位置",
            "GPT": "自回归逐步生成"
        }
    }
    
    print(f"{'特征':<12} {'BERT':<25} {'GPT':<25}")
    print("-" * 65)
    
    for feature, models in comparison.items():
        print(f"{feature:<12} {models['BERT']:<25} {models['GPT']:<25}")
    
    print()
    print("选择建议:")
    print("- 需要理解文本含义 → 选择BERT")
    print("- 需要生成文本内容 → 选择GPT")
    print("- 需要对话交互 → 选择GPT")
    print("- 需要文本分类 → 选择BERT")

bert_vs_gpt_comparison()
```

## 第三部分：Transformer的广泛应用

### 3.1 自然语言处理应用

```python
def nlp_applications():
    """Transformer在NLP中的应用"""
    
    print("\n=== Transformer在NLP中的应用 ===")
    
    applications = {
        "机器翻译": {
            "模型": "原始Transformer",
            "任务": "将一种语言翻译成另一种语言",
            "示例": "英文 → 中文",
            "关键技术": "编码器-解码器架构"
        },
        "文本摘要": {
            "模型": "BART, T5",
            "任务": "生成文本的简洁摘要",
            "示例": "长文章 → 关键要点",
            "关键技术": "序列到序列生成"
        },
        "问答系统": {
            "模型": "BERT, RoBERTa",
            "任务": "根据上下文回答问题",
            "示例": "阅读理解、知识问答",
            "关键技术": "双向编码理解"
        },
        "对话系统": {
            "模型": "GPT, ChatGPT",
            "任务": "与用户进行自然对话",
            "示例": "聊天机器人、AI助手",
            "关键技术": "自回归生成"
        },
        "代码生成": {
            "模型": "Codex, CodeT5",
            "任务": "根据描述生成代码",
            "示例": "自然语言 → Python代码",
            "关键技术": "多模态理解"
        }
    }
    
    for app_name, details in applications.items():
        print(f"\n{app_name}:")
        for key, value in details.items():
            print(f"  {key}: {value}")

nlp_applications()
```

### 3.2 计算机视觉应用

```python
def cv_applications():
    """Transformer在计算机视觉中的应用"""
    
    print("\n=== Transformer在计算机视觉中的应用 ===")
    
    print("Vision Transformer (ViT):")
    print("- 将图像分割成patches")
    print("- 每个patch作为一个token")
    print("- 使用标准Transformer处理")
    print()
    
    # ViT处理流程
    def vit_process_demo():
        """ViT处理流程演示"""
        
        print("ViT处理流程:")
        
        # 图像参数
        image_size = 224
        patch_size = 16
        num_patches = (image_size // patch_size) ** 2
        
        print(f"1. 输入图像: {image_size}×{image_size}×3")
        print(f"2. 分割patches: {patch_size}×{patch_size} patches")
        print(f"3. patches数量: {num_patches}")
        print(f"4. 线性投影: 每个patch → 768维向量")
        print(f"5. 位置编码: 添加位置信息")
        print(f"6. Transformer编码器: 处理序列")
        print(f"7. 分类头: 输出类别概率")
        
        print(f"\n序列长度: {num_patches + 1} (包含CLS token)")
        print("优势: 能够建立全局依赖关系")
    
    vit_process_demo()
    
    print("\n其他CV应用:")
    print("- DETR: 目标检测")
    print("- Swin Transformer: 层次化视觉表示")
    print("- CLIP: 图像-文本理解")
    print("- DALL-E: 文本到图像生成")

cv_applications()
```

### 3.3 多模态应用

```python
def multimodal_applications():
    """Transformer在多模态任务中的应用"""
    
    print("\n=== 多模态Transformer应用 ===")
    
    print("CLIP (Contrastive Language-Image Pre-training):")
    print("- 同时理解图像和文本")
    print("- 对比学习训练")
    print("- 零样本图像分类")
    print()
    
    print("应用示例:")
    
    # 图像描述生成
    print("1. 图像描述生成:")
    print("   输入: 一张猫的图片")
    print("   输出: 'A cute cat sitting on a sofa'")
    print()
    
    # 视觉问答
    print("2. 视觉问答 (VQA):")
    print("   输入: 图片 + '这张图片里有几只动物？'")
    print("   输出: '一只'")
    print()
    
    # 跨模态检索
    print("3. 跨模态检索:")
    print("   输入: '夕阳下的海滩'")
    print("   输出: 相关的海滩图片")
    print()
    
    print("技术要点:")
    print("- 统一的表示空间")
    print("- 跨模态注意力机制")
    print("- 大规模预训练")

multimodal_applications()
```

## 第四部分：现代大语言模型的发展

### 4.1 从GPT到ChatGPT的演进

```python
def llm_evolution():
    """大语言模型的发展历程"""
    
    print("\n=== 大语言模型发展历程 ===")
    
    models = [
        {
            "模型": "GPT-1 (2018)",
            "参数量": "117M",
            "特点": "首次证明无监督预训练的有效性",
            "突破": "Transformer + 无监督预训练"
        },
        {
            "模型": "GPT-2 (2019)",
            "参数量": "1.5B",
            "特点": "展现了规模化的威力",
            "突破": "零样本任务执行能力"
        },
        {
            "模型": "GPT-3 (2020)",
            "参数量": "175B",
            "特点": "强大的少样本学习能力",
            "突破": "涌现能力 (Emergent Abilities)"
        },
        {
            "模型": "ChatGPT (2022)",
            "参数量": "~175B",
            "特点": "对话优化，人类反馈训练",
            "突破": "RLHF (人类反馈强化学习)"
        },
        {
            "模型": "GPT-4 (2023)",
            "参数量": "未公开",
            "特点": "多模态能力，更强推理",
            "突破": "多模态理解与生成"
        }
    ]
    
    for model in models:
        print(f"\n{model['模型']}:")
        print(f"  参数量: {model['参数量']}")
        print(f"  特点: {model['特点']}")
        print(f"  突破: {model['突破']}")
    
    print("\n发展趋势:")
    print("1. 规模化: 参数量持续增长")
    print("2. 多模态: 文本+图像+音频")
    print("3. 对齐: 与人类价值观对齐")
    print("4. 效率: 更高效的训练和推理")

llm_evolution()
```

### 4.2 涌现能力（Emergent Abilities）

```python
def emergent_abilities():
    """大模型的涌现能力"""
    
    print("\n=== 大模型的涌现能力 ===")
    
    print("什么是涌现能力？")
    print("- 在小模型中不存在的能力")
    print("- 随着规模增大突然出现")
    print("- 难以从小规模实验中预测")
    print()
    
    abilities = {
        "少样本学习": {
            "描述": "仅需几个示例就能学会新任务",
            "示例": "给3个翻译例子，就能翻译新句子",
            "出现规模": "~1B参数"
        },
        "思维链推理": {
            "描述": "能够进行多步骤逻辑推理",
            "示例": "解决复杂数学问题的步骤分解",
            "出现规模": "~10B参数"
        },
        "代码理解": {
            "描述": "理解和生成程序代码",
            "示例": "根据描述写Python函数",
            "出现规模": "~10B参数"
        },
        "常识推理": {
            "描述": "运用常识知识进行推理",
            "示例": "理解隐含的因果关系",
            "出现规模": "~100B参数"
        }
    }
    
    for ability, details in abilities.items():
        print(f"{ability}:")
        for key, value in details.items():
            print(f"  {key}: {value}")
        print()
    
    print("涌现能力的意义:")
    print("- 展示了规模化的重要性")
    print("- 推动了大模型的发展")
    print("- 带来了新的应用可能")

emergent_abilities()
```

## 课堂总结

### 今天学到的核心概念

1. **完整Transformer**：编码器-解码器架构的协同工作
2. **BERT vs GPT**：理解型vs生成型的不同设计理念
3. **广泛应用**：从NLP到CV再到多模态的全面覆盖
4. **大模型发展**：从GPT-1到ChatGPT的演进历程
5. **涌现能力**：规模化带来的质的飞跃

### 关键洞察

- **架构决定能力**：编码器适合理解，解码器适合生成
- **规模带来质变**：大模型展现出小模型没有的能力
- **预训练范式**：无监督预训练+有监督微调的成功
- **多模态融合**：统一架构处理不同模态数据

### 思考题

1. 为什么BERT不能直接用于文本生成？
2. 大模型的涌现能力是如何产生的？
3. Transformer为什么能够成功应用到计算机视觉？

### 下节预告

下节课我们将学习AI模型的实战应用，包括API调用、模型部署和实际项目开发。

**预习建议**：了解OpenAI、Claude等AI服务的API使用方法，思考如何将AI能力集成到实际应用中。

## 课后作业

### 基础作业
1. 比较BERT和GPT在不同任务上的表现差异
2. 分析Vision Transformer相比CNN的优势和劣势
3. 调研一个多模态Transformer模型的应用案例

### 进阶作业
1. 实现一个简单的掩码语言模型
2. 设计一个基于Transformer的新应用场景
3. 分析大语言模型的涌现能力现象

### 思考题
1. 如何评估大语言模型的能力边界？
2. Transformer架构还有哪些改进空间？
3. 未来的AI模型可能会有什么新的架构突破？
