# 课时13：AI模型实战应用(API调用)（重写草稿，待审）

## 学习目标（Learning Objectives）
- 掌握主流AI API的使用方法
- 学会OpenAI、Claude、Gemini等平台的调用
- 了解API成本优化和错误处理
- 能够构建基于AI API的实际应用
- 掌握Prompt Engineering的基本技巧

## 第一部分：AI API生态概览

### 1.1 主流AI服务平台

```python
def ai_platforms_overview():
    """主流AI平台概览"""
    
    print("=== 主流AI服务平台 ===")
    
    platforms = {
        "OpenAI": {
            "主要模型": "GPT-4, GPT-3.5, DALL-E, Whisper",
            "特色": "最强大的语言模型，生态完善",
            "定价": "按token计费，GPT-4较贵",
            "适用场景": "对话、写作、代码生成、图像生成"
        },
        "Anthropic Claude": {
            "主要模型": "Claude-3 (Opus/Sonnet/Haiku)",
            "特色": "安全性强，长上下文支持",
            "定价": "按token计费，价格适中",
            "适用场景": "分析、推理、安全对话"
        },
        "Google Gemini": {
            "主要模型": "Gemini Pro, Gemini Vision",
            "特色": "多模态能力强，免费额度大",
            "定价": "有免费层，付费便宜",
            "适用场景": "多模态应用、成本敏感项目"
        },
        "百度文心": {
            "主要模型": "ERNIE-Bot, ERNIE-Bot-turbo",
            "特色": "中文优化，本土化服务",
            "定价": "相对便宜，有免费额度",
            "适用场景": "中文应用、企业服务"
        }
    }
    
    for platform, details in platforms.items():
        print(f"\n{platform}:")
        for key, value in details.items():
            print(f"  {key}: {value}")

ai_platforms_overview()
```

### 1.2 选择合适的AI服务

```python
def choose_ai_service():
    """如何选择合适的AI服务"""
    
    print("\n=== 选择AI服务的考虑因素 ===")
    
    factors = {
        "性能需求": {
            "高性能": "OpenAI GPT-4, Claude-3 Opus",
            "中等性能": "GPT-3.5, Claude-3 Sonnet",
            "基础性能": "Gemini Pro, 文心一言"
        },
        "成本预算": {
            "预算充足": "GPT-4, Claude-3 Opus",
            "预算适中": "GPT-3.5, Claude-3 Sonnet",
            "预算紧张": "Gemini Pro (免费层), 文心一言"
        },
        "应用场景": {
            "创意写作": "GPT-4, Claude-3",
            "代码生成": "GPT-4, Claude-3",
            "数据分析": "Claude-3, GPT-4",
            "多模态": "Gemini Vision, GPT-4V"
        },
        "语言支持": {
            "英文为主": "OpenAI, Claude",
            "中文为主": "文心一言, 通义千问",
            "多语言": "Gemini, GPT-4"
        }
    }
    
    for factor, options in factors.items():
        print(f"\n{factor}:")
        for scenario, recommendation in options.items():
            print(f"  {scenario}: {recommendation}")
    
    print("\n选择建议:")
    print("1. 先确定性能和成本要求")
    print("2. 考虑主要使用语言")
    print("3. 评估特殊功能需求")
    print("4. 测试多个平台效果")
    print("5. 考虑长期发展和稳定性")

choose_ai_service()
```

## 第二部分：OpenAI API实战

### 2.1 基础API调用

```python
import openai
import json
from typing import List, Dict

class OpenAIClient:
    """OpenAI API客户端封装"""
    
    def __init__(self, api_key: str):
        self.client = openai.OpenAI(api_key=api_key)
    
    def chat_completion(self, messages: List[Dict], model: str = "gpt-3.5-turbo"):
        """聊天完成API调用"""
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.7,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"API调用错误: {e}")
            return None
    
    def text_completion(self, prompt: str, model: str = "gpt-3.5-turbo-instruct"):
        """文本完成API调用"""
        try:
            response = self.client.completions.create(
                model=model,
                prompt=prompt,
                max_tokens=500,
                temperature=0.7
            )
            return response.choices[0].text.strip()
        except Exception as e:
            print(f"API调用错误: {e}")
            return None

def openai_basic_demo():
    """OpenAI基础使用演示"""
    
    print("=== OpenAI API基础使用 ===")
    
    # 注意：实际使用时需要设置真实的API密钥
    # client = OpenAIClient("your-api-key-here")
    
    print("1. 聊天对话示例:")
    messages = [
        {"role": "system", "content": "你是一个有帮助的AI助手。"},
        {"role": "user", "content": "请解释什么是机器学习？"}
    ]
    
    print("请求消息:")
    for msg in messages:
        print(f"  {msg['role']}: {msg['content']}")
    
    print("\n2. 文本生成示例:")
    prompt = "写一首关于人工智能的诗："
    print(f"提示词: {prompt}")
    
    print("\n3. 代码生成示例:")
    code_prompt = "用Python写一个计算斐波那契数列的函数："
    print(f"代码提示: {code_prompt}")
    
    print("\n注意事项:")
    print("- 需要有效的API密钥")
    print("- 注意token使用量和成本")
    print("- 处理API限制和错误")
    print("- 合理设置temperature和max_tokens")

openai_basic_demo()
```

### 2.2 高级功能使用

```python
def openai_advanced_features():
    """OpenAI高级功能演示"""
    
    print("\n=== OpenAI高级功能 ===")
    
    print("1. Function Calling (函数调用):")
    function_example = {
        "name": "get_weather",
        "description": "获取指定城市的天气信息",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "温度单位"
                }
            },
            "required": ["city"]
        }
    }
    
    print("函数定义示例:")
    print(json.dumps(function_example, indent=2, ensure_ascii=False))
    
    print("\n2. 流式响应 (Streaming):")
    streaming_code = '''
def stream_chat(client, messages):
    """流式聊天响应"""
    stream = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=messages,
        stream=True
    )
    
    for chunk in stream:
        if chunk.choices[0].delta.content is not None:
            print(chunk.choices[0].delta.content, end="")
    '''
    print(streaming_code)
    
    print("\n3. 图像生成 (DALL-E):")
    dalle_code = '''
def generate_image(client, prompt):
    """生成图像"""
    response = client.images.generate(
        model="dall-e-3",
        prompt=prompt,
        size="1024x1024",
        quality="standard",
        n=1
    )
    return response.data[0].url
    '''
    print(dalle_code)
    
    print("\n4. 语音转文字 (Whisper):")
    whisper_code = '''
def transcribe_audio(client, audio_file):
    """音频转文字"""
    with open(audio_file, "rb") as audio:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio
        )
    return transcript.text
    '''
    print(whisper_code)

openai_advanced_features()
```

## 第三部分：其他AI平台API

### 3.1 Claude API使用

```python
def claude_api_demo():
    """Claude API使用演示"""
    
    print("\n=== Claude API使用 ===")
    
    claude_code = '''
import anthropic

class ClaudeClient:
    def __init__(self, api_key):
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def chat(self, message, system_prompt=None):
        """Claude聊天"""
        messages = [{"role": "user", "content": message}]
        
        response = self.client.messages.create(
            model="claude-3-sonnet-20240229",
            max_tokens=1000,
            temperature=0.7,
            system=system_prompt,
            messages=messages
        )
        
        return response.content[0].text

# 使用示例
client = ClaudeClient("your-api-key")
response = client.chat(
    "解释量子计算的基本原理",
    system_prompt="你是一个物理学专家"
)
    '''
    
    print("Claude API特点:")
    print("- 支持长上下文 (最高200K tokens)")
    print("- 安全性和有用性平衡")
    print("- 擅长分析和推理任务")
    print("- 支持系统提示词")
    
    print("\nClaude代码示例:")
    print(claude_code)

claude_api_demo()
```

### 3.2 Google Gemini API

```python
def gemini_api_demo():
    """Gemini API使用演示"""
    
    print("\n=== Google Gemini API ===")
    
    gemini_code = '''
import google.generativeai as genai

class GeminiClient:
    def __init__(self, api_key):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-pro')
    
    def generate_text(self, prompt):
        """文本生成"""
        response = self.model.generate_content(prompt)
        return response.text
    
    def chat(self, message):
        """聊天对话"""
        chat = self.model.start_chat(history=[])
        response = chat.send_message(message)
        return response.text
    
    def analyze_image(self, image_path, prompt):
        """图像分析"""
        import PIL.Image
        
        img = PIL.Image.open(image_path)
        model = genai.GenerativeModel('gemini-pro-vision')
        response = model.generate_content([prompt, img])
        return response.text

# 使用示例
client = GeminiClient("your-api-key")
result = client.generate_text("写一个Python排序算法")
    '''
    
    print("Gemini API特点:")
    print("- 免费额度较大")
    print("- 多模态支持 (文本+图像)")
    print("- 响应速度快")
    print("- Google生态集成")
    
    print("\nGemini代码示例:")
    print(gemini_code)

gemini_api_demo()
```

## 第四部分：成本优化和错误处理

### 4.1 API成本优化

```python
def cost_optimization():
    """API成本优化策略"""
    
    print("\n=== API成本优化策略 ===")
    
    print("1. 模型选择优化:")
    model_costs = {
        "GPT-4": {"输入": "$30/1M tokens", "输出": "$60/1M tokens"},
        "GPT-3.5": {"输入": "$0.5/1M tokens", "输出": "$1.5/1M tokens"},
        "Claude-3 Opus": {"输入": "$15/1M tokens", "输出": "$75/1M tokens"},
        "Claude-3 Sonnet": {"输入": "$3/1M tokens", "输出": "$15/1M tokens"},
        "Gemini Pro": {"输入": "免费额度", "输出": "免费额度"}
    }
    
    for model, cost in model_costs.items():
        print(f"  {model}: 输入{cost['输入']}, 输出{cost['输出']}")
    
    print("\n2. Token使用优化:")
    optimization_tips = [
        "精简提示词，去除冗余信息",
        "使用更便宜的模型处理简单任务",
        "批量处理多个请求",
        "缓存常见查询结果",
        "设置合理的max_tokens限制",
        "使用流式响应减少等待时间"
    ]
    
    for i, tip in enumerate(optimization_tips, 1):
        print(f"  {i}. {tip}")
    
    print("\n3. 成本监控代码:")
    monitoring_code = '''
class CostTracker:
    def __init__(self):
        self.total_tokens = 0
        self.total_cost = 0
        self.model_rates = {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015}
        }
    
    def track_usage(self, model, input_tokens, output_tokens):
        """跟踪使用量和成本"""
        rates = self.model_rates.get(model, {"input": 0, "output": 0})
        
        cost = (input_tokens * rates["input"] + 
                output_tokens * rates["output"]) / 1000
        
        self.total_tokens += input_tokens + output_tokens
        self.total_cost += cost
        
        print(f"本次调用: {input_tokens + output_tokens} tokens, ${cost:.4f}")
        print(f"累计: {self.total_tokens} tokens, ${self.total_cost:.4f}")
    '''
    print(monitoring_code)

cost_optimization()
```

### 4.2 错误处理和重试机制

```python
def error_handling():
    """API错误处理和重试机制"""
    
    print("\n=== API错误处理 ===")
    
    print("常见错误类型:")
    errors = {
        "401 Unauthorized": "API密钥无效或过期",
        "429 Too Many Requests": "请求频率超限",
        "500 Internal Server Error": "服务器内部错误",
        "503 Service Unavailable": "服务暂时不可用",
        "timeout": "请求超时"
    }
    
    for error, description in errors.items():
        print(f"  {error}: {description}")
    
    print("\n重试机制实现:")
    retry_code = '''
import time
import random
from functools import wraps

def retry_with_backoff(max_retries=3, base_delay=1):
    """带指数退避的重试装饰器"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    
                    # 指数退避 + 随机抖动
                    delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                    print(f"重试 {attempt + 1}/{max_retries}, 等待 {delay:.2f}s")
                    time.sleep(delay)
            
            return None
        return wrapper
    return decorator

@retry_with_backoff(max_retries=3)
def safe_api_call(client, messages):
    """安全的API调用"""
    return client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=messages
    )
    '''
    print(retry_code)
    
    print("\n错误处理最佳实践:")
    best_practices = [
        "实现指数退避重试机制",
        "区分可重试和不可重试错误",
        "设置合理的超时时间",
        "记录详细的错误日志",
        "提供用户友好的错误信息",
        "实现降级策略"
    ]
    
    for i, practice in enumerate(best_practices, 1):
        print(f"  {i}. {practice}")

error_handling()
```

## 第五部分：Prompt Engineering基础

### 5.1 提示词设计原则

```python
def prompt_engineering_basics():
    """Prompt Engineering基础"""
    
    print("\n=== Prompt Engineering基础 ===")
    
    print("1. 清晰性原则:")
    examples = {
        "❌ 不好的提示": "写点关于AI的东西",
        "✅ 好的提示": "写一篇500字的文章，介绍人工智能在医疗领域的三个主要应用"
    }
    
    for label, example in examples.items():
        print(f"  {label}: {example}")
    
    print("\n2. 结构化提示模板:")
    template = '''
角色: 你是一个{role}
任务: {task}
格式: {format}
约束: {constraints}
示例: {examples}
    '''
    print(template)
    
    print("3. 常用提示技巧:")
    techniques = {
        "Few-shot Learning": "提供几个示例让模型学习模式",
        "Chain of Thought": "要求模型展示推理步骤",
        "Role Playing": "让模型扮演特定角色",
        "Step-by-step": "将复杂任务分解为步骤",
        "Output Format": "明确指定输出格式"
    }
    
    for technique, description in techniques.items():
        print(f"  {technique}: {description}")

prompt_engineering_basics()
```

### 5.2 实用提示词模板

```python
def prompt_templates():
    """实用提示词模板"""
    
    print("\n=== 实用提示词模板 ===")
    
    templates = {
        "代码生成": '''
请用{language}编写一个{function_description}的函数。

要求:
1. 函数名: {function_name}
2. 参数: {parameters}
3. 返回值: {return_type}
4. 包含注释和错误处理

示例输入: {example_input}
期望输出: {example_output}
        ''',
        
        "文本分析": '''
请分析以下文本的{analysis_type}:

文本: "{text}"

请从以下角度分析:
1. {aspect1}
2. {aspect2}
3. {aspect3}

输出格式: JSON
        ''',
        
        "创意写作": '''
写一个{genre}故事，要求:

主题: {theme}
长度: {length}
风格: {style}
目标读者: {audience}

故事要素:
- 主角: {protagonist}
- 设定: {setting}
- 冲突: {conflict}
        ''',
        
        "问题解答": '''
我是一个{user_level}，请帮我解答以下问题:

问题: {question}

请用{explanation_style}的方式回答，包括:
1. 简洁的答案
2. 详细的解释
3. 相关的例子
4. 进一步学习的建议
        '''
    }
    
    for template_name, template in templates.items():
        print(f"{template_name}模板:")
        print(template)
        print("-" * 50)

prompt_templates()
```

## 第六部分：实际项目案例

### 6.1 AI聊天机器人

```python
def chatbot_project():
    """AI聊天机器人项目"""
    
    print("\n=== AI聊天机器人项目 ===")
    
    chatbot_code = '''
class AIChattBot:
    def __init__(self, api_key, model="gpt-3.5-turbo"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.conversation_history = []
        self.system_prompt = "你是一个友善、有帮助的AI助手。"
    
    def add_message(self, role, content):
        """添加消息到对话历史"""
        self.conversation_history.append({
            "role": role,
            "content": content
        })
        
        # 保持对话历史在合理长度内
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
    
    def chat(self, user_message):
        """处理用户消息"""
        self.add_message("user", user_message)
        
        messages = [
            {"role": "system", "content": self.system_prompt}
        ] + self.conversation_history
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=500
            )
            
            ai_response = response.choices[0].message.content
            self.add_message("assistant", ai_response)
            
            return ai_response
            
        except Exception as e:
            return f"抱歉，发生了错误: {e}"
    
    def reset_conversation(self):
        """重置对话"""
        self.conversation_history = []

# 使用示例
bot = AIChattBot("your-api-key")
while True:
    user_input = input("你: ")
    if user_input.lower() in ['quit', 'exit', '退出']:
        break
    
    response = bot.chat(user_input)
    print(f"AI: {response}")
    '''
    
    print("聊天机器人功能特点:")
    print("- 维护对话历史")
    print("- 错误处理")
    print("- 对话长度控制")
    print("- 可自定义系统提示")
    
    print("\n代码实现:")
    print(chatbot_code)

chatbot_project()
```

### 6.2 文档智能问答系统

```python
def document_qa_system():
    """文档智能问答系统"""
    
    print("\n=== 文档智能问答系统 ===")
    
    print("系统架构:")
    print("1. 文档预处理 → 分块")
    print("2. 向量化 → 存储到向量数据库")
    print("3. 问题检索 → 找到相关文档片段")
    print("4. 生成回答 → 基于检索到的内容")
    
    qa_code = '''
import openai
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class DocumentQA:
    def __init__(self, api_key):
        self.client = openai.OpenAI(api_key=api_key)
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.documents = []
        self.embeddings = []
    
    def add_document(self, text, chunk_size=500):
        """添加文档并分块"""
        chunks = self.split_text(text, chunk_size)
        
        for chunk in chunks:
            self.documents.append(chunk)
            embedding = self.encoder.encode([chunk])
            self.embeddings.append(embedding[0])
    
    def split_text(self, text, chunk_size):
        """文本分块"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)
        
        return chunks
    
    def search_relevant_docs(self, question, top_k=3):
        """检索相关文档"""
        question_embedding = self.encoder.encode([question])
        
        similarities = cosine_similarity(
            question_embedding, 
            self.embeddings
        )[0]
        
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        relevant_docs = [self.documents[i] for i in top_indices]
        
        return relevant_docs
    
    def answer_question(self, question):
        """回答问题"""
        relevant_docs = self.search_relevant_docs(question)
        context = "\\n\\n".join(relevant_docs)
        
        prompt = f"""
基于以下文档内容回答问题:

文档内容:
{context}

问题: {question}

请基于文档内容给出准确的回答。如果文档中没有相关信息，请说明。
        """
        
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        return response.choices[0].message.content

# 使用示例
qa_system = DocumentQA("your-api-key")
qa_system.add_document("你的文档内容...")
answer = qa_system.answer_question("你的问题")
    '''
    
    print("\n代码实现:")
    print(qa_code)

document_qa_system()
```

## 课堂总结

### 今天学到的核心技能

1. **API调用**：掌握主流AI平台的API使用方法
2. **成本优化**：学会控制API使用成本的策略
3. **错误处理**：实现稳定可靠的API调用机制
4. **Prompt Engineering**：设计有效的提示词
5. **实际应用**：构建基于AI API的实用系统

### 关键要点

- **选择合适的模型**：根据需求平衡性能和成本
- **优化提示词**：清晰、具体、结构化的提示
- **处理异常**：实现重试机制和错误处理
- **监控成本**：跟踪token使用量和费用
- **用户体验**：提供流畅的交互体验

### 思考题

1. 如何在保证质量的前提下降低API成本？
2. 什么样的提示词能够获得更好的回答质量？
3. 如何评估不同AI模型在特定任务上的表现？

### 下节预告

下节课我们将学习AI辅助编程工具，包括Cursor、Claude Code等现代开发工具的使用。

**预习建议**：了解GitHub Copilot、Cursor等AI编程工具，思考AI如何改变软件开发流程。

## 课后作业

### 基础作业
1. 注册一个AI平台账号，完成基础API调用
2. 设计5个不同类型任务的提示词模板
3. 实现一个简单的成本跟踪器

### 进阶作业
1. 构建一个多模型对比工具，比较不同AI的回答质量
2. 实现一个带有重试机制的API客户端
3. 开发一个基于AI API的实用小工具

### 思考题
1. 如何设计一个AI API的缓存策略？
2. 在什么情况下应该选择本地模型而不是API？
3. 如何评估AI生成内容的质量和可靠性？
