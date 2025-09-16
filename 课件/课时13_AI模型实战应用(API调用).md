# 第13课时：AI模型实战应用（API调用）

## 课程信息
- **课时时长**：120分钟
- **适用对象**：高中生AI社团成员
- **教学方式**：理论讲解 + 实战编程 + 项目实践
- **先修知识**：Python基础、HTTP协议基础概念

## 教学目标

### 知识目标
- 理解AI API的基本概念和工作原理
- 掌握主流AI平台API的使用方法
- 学会API认证、调用和错误处理
- 理解HTTP协议在API调用中的作用

### 能力目标
- 能够独立调用OpenAI、Claude、Gemini等AI API
- 能够实现API密钥的安全管理
- 能够进行Prompt Engineering优化
- 能够构建简单的AI应用程序

### 素养目标
- 培养成本意识和资源优化思维
- 增强信息安全和隐私保护意识
- 提升问题解决和系统思维能力

## 课程大纲

### 第一部分：API基础理论（30分钟）
1. **API概念与HTTP协议回顾**（10分钟）
2. **AI API生态系统介绍**（10分钟）
3. **API认证与安全机制**（10分钟）

### 第二部分：主流AI API实战（50分钟）
1. **OpenAI API深度使用**（20分钟）
2. **Anthropic Claude API实践**（15分钟）
3. **Google Gemini API体验**（15分钟）

### 第三部分：高级应用开发（30分钟）
1. **聊天机器人项目实战**（15分钟）
2. **多模态API应用**（15分钟）

### 第四部分：优化与最佳实践（10分钟）
1. **成本控制策略**（5分钟）
2. **错误处理与监控**（5分钟）

---

## 第一部分：API基础理论（30分钟）

### 1.1 API概念与HTTP协议回顾（10分钟）

#### 什么是API？
API（Application Programming Interface，应用程序接口）是不同软件组件之间通信的桥梁。

**API概念图：**
```
客户端 → API接口 → 服务器 → 数据库
   ↑                           ↓
用户请求                      返回数据
```

#### HTTP协议基础
HTTP是超文本传输协议，是Web服务的基础：

```python
# HTTP请求的基本结构
"""
GET /api/v1/chat/completions HTTP/1.1
Host: api.openai.com
Authorization: Bearer sk-your-api-key
Content-Type: application/json

{
    "model": "gpt-3.5-turbo",
    "messages": [{"role": "user", "content": "Hello!"}]
}
"""
```

#### 常用HTTP方法
- **GET**：获取数据
- **POST**：发送数据
- **PUT**：更新数据
- **DELETE**：删除数据

#### REST API设计原则
```python
# 良好的API设计示例
endpoints = {
    "获取模型列表": "GET /v1/models",
    "创建对话": "POST /v1/chat/completions",
    "获取对话历史": "GET /v1/conversations/{id}",
    "删除对话": "DELETE /v1/conversations/{id}"
}
```

### 1.2 AI API生态系统介绍（10分钟）

#### 主流AI服务商对比

| 服务商 | 主要模型 | 特点 | 价格区间 |
|--------|----------|------|----------|
| OpenAI | GPT-3.5/4, DALL-E | 综合能力强，生态完善 | $0.0015-0.06/1K tokens |
| Anthropic | Claude-2/3 | 长文本处理，安全性高 | $0.008-0.024/1K tokens |
| Google | Gemini Pro | 多模态，免费额度大 | 免费60次/分钟 |
| 百度 | 文心一言 | 中文优化，本土化 | ¥0.012/1K tokens |

#### API服务架构图
```
用户应用 → API网关 → 负载均衡 → AI模型服务器 → 返回结果
   ↓         ↓         ↓           ↓
  认证    限流监控   路由分发    模型推理
```

### 1.3 API认证与安全机制（10分钟）

#### 常见认证方式

**1. API Key认证（最常用）**
```python
headers = {
    "Authorization": "Bearer sk-your-api-key",
    "Content-Type": "application/json"
}
```

**2. OAuth 2.0认证**
```python
# OAuth流程示例
auth_url = "https://accounts.google.com/oauth2/auth"
params = {
    "client_id": "your-client-id",
    "response_type": "code",
    "scope": "https://www.googleapis.com/auth/cloud-platform",
    "redirect_uri": "your-callback-url"
}
```

#### 安全最佳实践

**环境变量管理**
```python
import os
from dotenv import load_dotenv

# 加载.env文件
load_dotenv()

class APIConfig:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    
    @classmethod
    def validate_keys(cls):
        """验证所有API密钥是否已设置"""
        required_keys = ["OPENAI_API_KEY", "CLAUDE_API_KEY"]
        missing_keys = []
        
        for key in required_keys:
            if not getattr(cls, key):
                missing_keys.append(key)
                
        if missing_keys:
            raise ValueError(f"缺少API密钥: {missing_keys}")
```

**.env文件示例**
```bash
# .env
OPENAI_API_KEY=sk-your-openai-key-here
CLAUDE_API_KEY=your-claude-key-here
GOOGLE_API_KEY=your-google-key-here

# 永远不要提交到Git仓库
# 添加到.gitignore文件中
```

**密钥轮换策略**
```python
import datetime
import logging

class KeyRotationManager:
    def __init__(self):
        self.key_created_date = datetime.datetime.now()
        self.rotation_interval = datetime.timedelta(days=30)  # 30天轮换
        
    def is_key_expired(self):
        """检查密钥是否需要轮换"""
        return datetime.datetime.now() - self.key_created_date > self.rotation_interval
        
    def log_key_usage(self, endpoint, tokens_used):
        """记录API使用情况"""
        logging.info(f"API调用: {endpoint}, Tokens: {tokens_used}, 时间: {datetime.datetime.now()}")
```

---

## 第二部分：主流AI API实战（50分钟）

### 2.1 OpenAI API深度使用（20分钟）

#### 环境搭建与基础配置

```python
# 安装必要的库
"""
pip install openai python-dotenv requests tiktoken
"""

import openai
import os
from dotenv import load_dotenv
import tiktoken

# 加载环境变量
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

class OpenAIClient:
    def __init__(self, api_key=None):
        self.client = openai.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.models = self.get_available_models()
        
    def get_available_models(self):
        """获取可用模型列表"""
        try:
            models = self.client.models.list()
            return [model.id for model in models.data if model.id.startswith('gpt')]
        except Exception as e:
            print(f"获取模型列表失败: {e}")
            return ["gpt-3.5-turbo", "gpt-4"]  # 默认模型
```

#### 文本生成API详解

```python
class ChatCompletionHelper:
    def __init__(self, client):
        self.client = client
        
    def simple_chat(self, prompt, model="gpt-3.5-turbo"):
        """简单对话"""
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "你是一个有用的AI助手。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"错误: {e}"
    
    def conversation_chat(self, messages, model="gpt-3.5-turbo"):
        """多轮对话"""
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.7,
                max_tokens=1500,
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"错误: {e}"
    
    def stream_chat(self, prompt, model="gpt-3.5-turbo"):
        """流式对话（实时返回）"""
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                stream=True
            )
            
            full_response = ""
            for chunk in response:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    print(content, end="", flush=True)
                    full_response += content
            print()  # 换行
            return full_response
        except Exception as e:
            return f"错误: {e}"

# 使用示例
client = OpenAIClient()
chat_helper = ChatCompletionHelper(client.client)

# 简单对话
result = chat_helper.simple_chat("什么是人工智能？")
print("AI回复:", result)

# 多轮对话
conversation = [
    {"role": "system", "content": "你是一个Python编程导师。"},
    {"role": "user", "content": "如何创建一个列表？"},
    {"role": "assistant", "content": "在Python中，你可以使用方括号创建列表：my_list = [1, 2, 3]"},
    {"role": "user", "content": "如何向列表添加元素？"}
]
result = chat_helper.conversation_chat(conversation)
print("多轮对话结果:", result)
```

#### 图像生成API（DALL-E）

```python
class ImageGenerationHelper:
    def __init__(self, client):
        self.client = client
        
    def generate_image(self, prompt, size="1024x1024", quality="standard", n=1):
        """生成图像"""
        try:
            response = self.client.images.generate(
                model="dall-e-3",
                prompt=prompt,
                size=size,
                quality=quality,
                n=n
            )
            
            image_urls = [img.url for img in response.data]
            return image_urls
        except Exception as e:
            return f"图像生成错误: {e}"
    
    def save_image_from_url(self, url, filename):
        """从URL保存图像到本地"""
        import requests
        from PIL import Image
        from io import BytesIO
        
        try:
            response = requests.get(url)
            img = Image.open(BytesIO(response.content))
            img.save(filename)
            return f"图像已保存为: {filename}"
        except Exception as e:
            return f"保存图像失败: {e}"

# 使用示例
image_helper = ImageGenerationHelper(client.client)

# 生成图像
prompt = "一只可爱的橙色小猫在花园里玩耍，卡通风格，高质量"
image_urls = image_helper.generate_image(prompt)
print("生成的图像URL:", image_urls)

# 保存图像
if image_urls and isinstance(image_urls, list):
    result = image_helper.save_image_from_url(image_urls[0], "generated_cat.png")
    print(result)
```

#### Token计算与成本管理

```python
class TokenManager:
    def __init__(self):
        # OpenAI定价（2024年数据，实际价格可能变化）
        self.pricing = {
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},  # per 1K tokens
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03}
        }
    
    def count_tokens(self, text, model="gpt-3.5-turbo"):
        """计算文本的token数量"""
        try:
            encoding = tiktoken.encoding_for_model(model)
            return len(encoding.encode(text))
        except:
            # 粗略估算：1个token ≈ 0.75个英文单词 或 1.5个中文字符
            if any('\u4e00' <= char <= '\u9fff' for char in text):  # 包含中文
                return len(text) // 1.5
            else:  # 英文
                return len(text.split()) * 1.33
    
    def estimate_cost(self, prompt, response, model="gpt-3.5-turbo"):
        """估算API调用成本"""
        input_tokens = self.count_tokens(prompt, model)
        output_tokens = self.count_tokens(response, model)
        
        if model in self.pricing:
            input_cost = (input_tokens / 1000) * self.pricing[model]["input"]
            output_cost = (output_tokens / 1000) * self.pricing[model]["output"]
            total_cost = input_cost + output_cost
            
            return {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "input_cost": round(input_cost, 6),
                "output_cost": round(output_cost, 6),
                "total_cost": round(total_cost, 6),
                "currency": "USD"
            }
        else:
            return {"error": f"模型 {model} 的定价信息不可用"}

# 使用示例
token_manager = TokenManager()

prompt = "请详细解释什么是机器学习，包括其主要类型和应用领域。"
response = chat_helper.simple_chat(prompt)

cost_info = token_manager.estimate_cost(prompt, response)
print("成本分析:", cost_info)
```

### 2.2 Anthropic Claude API实践（15分钟）

```python
import anthropic

class ClaudeClient:
    def __init__(self, api_key=None):
        self.client = anthropic.Anthropic(api_key=api_key or os.getenv("CLAUDE_API_KEY"))
        
    def chat(self, prompt, model="claude-3-haiku-20240307", max_tokens=1000):
        """Claude对话"""
        try:
            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return response.content[0].text
        except Exception as e:
            return f"Claude API错误: {e}"
    
    def long_context_analysis(self, long_text, question):
        """长文本分析（Claude的优势）"""
        prompt = f"""
        请分析以下文本并回答问题：

        文本内容：
        {long_text}

        问题：{question}

        请提供详细的分析和回答。
        """
        
        return self.chat(prompt, model="claude-3-sonnet-20240229", max_tokens=2000)

# 使用示例
claude_client = ClaudeClient()

# 基础对话
result = claude_client.chat("请用Python写一个简单的爬虫例子")
print("Claude回复:", result)

# 长文本分析示例
long_text = """
人工智能（AI）是计算机科学的一个分支，它致力于创建能够执行通常需要人类智能的任务的机器。
AI的历史可以追溯到1950年代，当时计算机科学家开始探索机器是否能够"思考"...
[这里可以是很长的文本，Claude支持100k+ tokens]
"""

analysis = claude_client.long_context_analysis(long_text, "AI发展的主要里程碑是什么？")
print("长文本分析:", analysis)
```

### 2.3 Google Gemini API体验（15分钟）

```python
import google.generativeai as genai

class GeminiClient:
    def __init__(self, api_key=None):
        genai.configure(api_key=api_key or os.getenv("GOOGLE_API_KEY"))
        self.model = genai.GenerativeModel('gemini-pro')
        self.vision_model = genai.GenerativeModel('gemini-pro-vision')
        
    def text_generation(self, prompt):
        """文本生成"""
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Gemini错误: {e}"
    
    def vision_analysis(self, image_path, prompt="描述这张图片"):
        """图像分析"""
        try:
            import PIL.Image as Image
            img = Image.open(image_path)
            
            response = self.vision_model.generate_content([prompt, img])
            return response.text
        except Exception as e:
            return f"图像分析错误: {e}"
    
    def chat_session(self):
        """创建聊天会话"""
        chat = self.model.start_chat(history=[])
        return chat

# 使用示例
gemini_client = GeminiClient()

# 文本生成
result = gemini_client.text_generation("解释量子计算的基本原理")
print("Gemini回复:", result)

# 多轮对话
chat = gemini_client.chat_session()
response1 = chat.send_message("你好，我想学习Python")
print("回复1:", response1.text)

response2 = chat.send_message("从哪里开始比较好？")
print("回复2:", response2.text)

# 如果有图片文件，可以测试图像分析
# result = gemini_client.vision_analysis("test_image.jpg", "这张图片里有什么？")
# print("图像分析结果:", result)
```

---

## 第三部分：高级应用开发（30分钟）

### 3.1 聊天机器人项目实战（15分钟）

```python
import json
import datetime
from typing import List, Dict

class MultiBotChatSystem:
    """多AI聊天机器人系统"""
    
    def __init__(self):
        self.openai_client = OpenAIClient()
        self.claude_client = ClaudeClient()
        self.gemini_client = GeminiClient()
        self.conversation_history = []
        self.current_model = "openai"
        
    def add_message(self, role: str, content: str, model: str = None):
        """添加消息到历史记录"""
        message = {
            "role": role,
            "content": content,
            "model": model or self.current_model,
            "timestamp": datetime.datetime.now().isoformat()
        }
        self.conversation_history.append(message)
        
    def get_response(self, user_input: str, model: str = None) -> str:
        """获取AI响应"""
        model = model or self.current_model
        
        try:
            if model == "openai":
                # 构建OpenAI消息格式
                messages = []
                for msg in self.conversation_history[-10:]:  # 只保留最近10条消息
                    if msg["role"] in ["user", "assistant"]:
                        messages.append({"role": msg["role"], "content": msg["content"]})
                messages.append({"role": "user", "content": user_input})
                
                chat_helper = ChatCompletionHelper(self.openai_client.client)
                response = chat_helper.conversation_chat(messages)
                
            elif model == "claude":
                response = self.claude_client.chat(user_input)
                
            elif model == "gemini":
                response = self.gemini_client.text_generation(user_input)
                
            else:
                response = "不支持的模型类型"
            
            # 记录对话
            self.add_message("user", user_input, model)
            self.add_message("assistant", response, model)
            
            return response
            
        except Exception as e:
            error_msg = f"获取响应时出错: {e}"
            self.add_message("system", error_msg, model)
            return error_msg
    
    def switch_model(self, model: str):
        """切换AI模型"""
        valid_models = ["openai", "claude", "gemini"]
        if model in valid_models:
            self.current_model = model
            self.add_message("system", f"已切换到 {model} 模型")
            return f"已切换到 {model} 模型"
        else:
            return f"无效的模型名称。支持的模型: {valid_models}"
    
    def save_conversation(self, filename: str):
        """保存对话历史"""
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(self.conversation_history, f, ensure_ascii=False, indent=2)
            return f"对话已保存到 {filename}"
        except Exception as e:
            return f"保存失败: {e}"
    
    def load_conversation(self, filename: str):
        """加载对话历史"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                self.conversation_history = json.load(f)
            return f"已从 {filename} 加载对话"
        except Exception as e:
            return f"加载失败: {e}"
    
    def get_conversation_stats(self):
        """获取对话统计"""
        total_messages = len(self.conversation_history)
        user_messages = len([msg for msg in self.conversation_history if msg["role"] == "user"])
        assistant_messages = len([msg for msg in self.conversation_history if msg["role"] == "assistant"])
        
        model_usage = {}
        for msg in self.conversation_history:
            model = msg.get("model", "unknown")
            model_usage[model] = model_usage.get(model, 0) + 1
        
        return {
            "total_messages": total_messages,
            "user_messages": user_messages,
            "assistant_messages": assistant_messages,
            "model_usage": model_usage
        }

# 简单的命令行界面
class ChatBotCLI:
    def __init__(self):
        self.bot_system = MultiBotChatSystem()
        
    def run(self):
        """运行聊天机器人"""
        print("🤖 多AI聊天机器人系统")
        print("命令:")
        print("  /switch <model>  - 切换AI模型 (openai/claude/gemini)")
        print("  /save <file>     - 保存对话")
        print("  /load <file>     - 加载对话")
        print("  /stats           - 显示统计信息")
        print("  /quit            - 退出")
        print("-" * 50)
        
        while True:
            try:
                user_input = input(f"\n[{self.bot_system.current_model}] 你: ").strip()
                
                if not user_input:
                    continue
                    
                if user_input.startswith('/'):
                    self.handle_command(user_input)
                else:
                    print("🤖 AI: ", end="")
                    response = self.bot_system.get_response(user_input)
                    print(response)
                    
            except KeyboardInterrupt:
                print("\n\n再见！")
                break
    
    def handle_command(self, command: str):
        """处理命令"""
        parts = command.split()
        cmd = parts[0]
        
        if cmd == "/switch" and len(parts) > 1:
            result = self.bot_system.switch_model(parts[1])
            print(f"系统: {result}")
            
        elif cmd == "/save" and len(parts) > 1:
            result = self.bot_system.save_conversation(parts[1])
            print(f"系统: {result}")
            
        elif cmd == "/load" and len(parts) > 1:
            result = self.bot_system.load_conversation(parts[1])
            print(f"系统: {result}")
            
        elif cmd == "/stats":
            stats = self.bot_system.get_conversation_stats()
            print("📊 对话统计:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
                
        elif cmd == "/quit":
            print("再见！")
            exit()
            
        else:
            print("未知命令或参数不足")

# 启动聊天机器人（在实际使用时取消注释）
# if __name__ == "__main__":
#     cli = ChatBotCLI()
#     cli.run()
```

### 3.2 多模态API应用（15分钟）

```python
import base64
import requests
from PIL import Image
import io

class MultiModalAIApp:
    """多模态AI应用"""
    
    def __init__(self):
        self.openai_client = OpenAIClient()
        self.gemini_client = GeminiClient()
        
    def image_to_base64(self, image_path: str) -> str:
        """将图片转换为base64编码"""
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return encoded_string
    
    def analyze_image_with_gpt4v(self, image_path: str, prompt: str = "描述这张图片"):
        """使用GPT-4V分析图片"""
        try:
            base64_image = self.image_to_base64(image_path)
            
            response = self.openai_client.client.chat.completions.create(
                model="gpt-4-vision-preview",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"图片分析错误: {e}"
    
    def generate_and_analyze_image(self, generation_prompt: str, analysis_prompt: str = "详细描述这张图片"):
        """生成图片并分析"""
        # 1. 生成图片
        image_helper = ImageGenerationHelper(self.openai_client.client)
        image_urls = image_helper.generate_image(generation_prompt)
        
        if not image_urls or isinstance(image_urls, str):
            return f"图片生成失败: {image_urls}"
        
        # 2. 下载图片
        try:
            response = requests.get(image_urls[0])
            img = Image.open(io.BytesIO(response.content))
            temp_path = "temp_generated_image.png"
            img.save(temp_path)
            
            # 3. 分析图片
            analysis = self.analyze_image_with_gpt4v(temp_path, analysis_prompt)
            
            return {
                "generation_prompt": generation_prompt,
                "image_url": image_urls[0],
                "analysis_prompt": analysis_prompt,
                "analysis_result": analysis
            }
            
        except Exception as e:
            return f"处理失败: {e}"
    
    def text_to_speech_to_text_workflow(self, text: str):
        """文本转语音再转文本的工作流"""
        # 注意：这需要额外的语音API，这里提供概念性代码
        
        workflow_steps = {
            "1_original_text": text,
            "2_tts_note": "使用Azure Speech Services或Google TTS API将文本转为语音",
            "3_stt_note": "使用Whisper API或Google STT将语音转回文本",
            "4_comparison": "比较原文本与转换后文本的差异"
        }
        
        # 实际实现需要相关API密钥和服务
        return workflow_steps
    
    def create_educational_content(self, topic: str):
        """创建教育内容（文本+图片）"""
        # 1. 生成教学文本
        text_prompt = f"创建关于'{topic}'的简明教学内容，包括定义、原理和应用示例。"
        educational_text = ChatCompletionHelper(self.openai_client.client).simple_chat(text_prompt)
        
        # 2. 生成配图
        image_prompt = f"create an educational illustration about {topic}, simple and clear style"
        image_urls = ImageGenerationHelper(self.openai_client.client).generate_image(image_prompt)
        
        return {
            "topic": topic,
            "educational_text": educational_text,
            "illustration_url": image_urls[0] if image_urls and isinstance(image_urls, list) else None,
            "created_at": datetime.datetime.now().isoformat()
        }

# 使用示例
multimodal_app = MultiModalAIApp()

# 生成并分析图片
result = multimodal_app.generate_and_analyze_image(
    "一只可爱的机器人在教室里教学生编程",
    "分析这张图片中的教育元素和技术元素"
)
print("生成并分析结果:", result)

# 创建教育内容
edu_content = multimodal_app.create_educational_content("人工智能的基本概念")
print("教育内容:", edu_content)
```

---

## 第四部分：优化与最佳实践（10分钟）

### 4.1 成本控制策略（5分钟）

```python
class CostOptimizer:
    """成本优化器"""
    
    def __init__(self):
        self.daily_budget = 10.0  # 每日预算（美元）
        self.current_spend = 0.0
        self.call_cache = {}
        
    def smart_model_selection(self, task_type: str, complexity: str) -> str:
        """智能模型选择"""
        selection_matrix = {
            ("translation", "simple"): "gpt-3.5-turbo",
            ("translation", "complex"): "gpt-4",
            ("coding", "simple"): "gpt-3.5-turbo",
            ("coding", "complex"): "gpt-4",
            ("analysis", "simple"): "claude-instant",
            ("analysis", "complex"): "claude-2",
            ("creative", "any"): "gpt-4"
        }
        
        return selection_matrix.get((task_type, complexity), "gpt-3.5-turbo")
    
    def check_budget(self, estimated_cost: float) -> bool:
        """检查预算"""
        return (self.current_spend + estimated_cost) <= self.daily_budget
    
    def optimize_prompt(self, prompt: str) -> str:
        """优化提示词以减少token使用"""
        optimizations = {
            "请详细说明": "说明",
            "请你帮我": "",
            "非常感谢": "",
            "麻烦您": ""
        }
        
        optimized = prompt
        for old, new in optimizations.items():
            optimized = optimized.replace(old, new)
        
        return optimized.strip()
    
    def batch_processing(self, prompts: List[str]) -> str:
        """批处理多个提示"""
        if len(prompts) <= 1:
            return prompts[0] if prompts else ""
        
        batch_prompt = "请分别回答以下问题：\n"
        for i, prompt in enumerate(prompts, 1):
            batch_prompt += f"{i}. {prompt}\n"
        
        return batch_prompt

# 成本监控示例
cost_optimizer = CostOptimizer()

# 智能模型选择
model = cost_optimizer.smart_model_selection("coding", "complex")
print(f"推荐模型: {model}")

# 提示词优化
original = "请你详细说明什么是机器学习，麻烦您说得详细一些，非常感谢！"
optimized = cost_optimizer.optimize_prompt(original)
print(f"原始: {original}")
print(f"优化: {optimized}")

# 批处理
questions = [
    "什么是Python?",
    "如何安装Python?",
    "Python有什么优势?"
]
batch_prompt = cost_optimizer.batch_processing(questions)
print(f"批处理提示: {batch_prompt}")
```

### 4.2 错误处理与监控（5分钟）

```python
import logging
import time
from functools import wraps

class APIErrorHandler:
    """API错误处理器"""
    
    def __init__(self):
        self.setup_logging()
        self.retry_config = {
            "max_retries": 3,
            "base_delay": 1,
            "max_delay": 60
        }
    
    def setup_logging(self):
        """设置日志"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('api_calls.log', encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def retry_with_backoff(self, func):
        """带退避策略的重试装饰器"""
        @wraps(func)
        def wrapper(*args, **kwargs):
            max_retries = self.retry_config["max_retries"]
            base_delay = self.retry_config["base_delay"]
            
            for attempt in range(max_retries + 1):
                try:
                    result = func(*args, **kwargs)
                    if attempt > 0:
                        self.logger.info(f"函数 {func.__name__} 在第 {attempt + 1} 次尝试后成功")
                    return result
                    
                except Exception as e:
                    if attempt == max_retries:
                        self.logger.error(f"函数 {func.__name__} 在 {max_retries + 1} 次尝试后仍然失败: {e}")
                        raise e
                    
                    delay = min(base_delay * (2 ** attempt), self.retry_config["max_delay"])
                    self.logger.warning(f"函数 {func.__name__} 第 {attempt + 1} 次尝试失败: {e}，{delay}秒后重试")
                    time.sleep(delay)
                    
        return wrapper
    
    def safe_api_call(self, api_func, *args, **kwargs):
        """安全的API调用"""
        try:
            start_time = time.time()
            result = api_func(*args, **kwargs)
            end_time = time.time()
            
            self.logger.info(f"API调用成功: {api_func.__name__}, 耗时: {end_time - start_time:.2f}秒")
            return {"success": True, "data": result, "error": None}
            
        except Exception as e:
            self.logger.error(f"API调用失败: {api_func.__name__}, 错误: {e}")
            return {"success": False, "data": None, "error": str(e)}

# 使用示例
error_handler = APIErrorHandler()

@error_handler.retry_with_backoff
def unreliable_api_call():
    """模拟不可靠的API调用"""
    import random
    if random.random() < 0.7:  # 70%的失败率
        raise Exception("API临时不可用")
    return "API调用成功！"

# 测试错误处理
try:
    result = unreliable_api_call()
    print(f"结果: {result}")
except Exception as e:
    print(f"最终失败: {e}")

# 安全API调用示例
def test_openai_call():
    client = OpenAIClient()
    chat_helper = ChatCompletionHelper(client.client)
    return chat_helper.simple_chat("你好")

result = error_handler.safe_api_call(test_openai_call)
print(f"安全调用结果: {result}")
```

---

## 课堂练习与实践

### 练习1：API密钥配置（5分钟）
1. 创建.env文件，配置API密钥
2. 编写密钥验证函数
3. 测试不同API的连接

### 练习2：简单聊天机器人（10分钟）
1. 选择一个AI API实现基础对话
2. 添加历史记录功能
3. 实现简单的错误处理

### 练习3：成本计算器（5分钟）
1. 实现token计数功能
2. 计算API调用成本
3. 设置预算告警

## 课后作业

### 基础作业
1. **API封装库**：创建一个通用的AI API封装库，支持OpenAI、Claude和Gemini
2. **聊天记录分析器**：分析聊天记录，统计使用情况和成本

### 进阶作业
1. **智能路由系统**：根据任务类型自动选择最合适的AI模型
2. **多模态应用**：结合文本、图像和语音API创建综合应用

### 挑战作业
1. **AI助教系统**：构建一个AI助教，能够回答学生问题并生成教学材料
2. **成本优化框架**：设计并实现一个完整的API成本优化框架

## 相关资源

### 官方文档
- [OpenAI API文档](https://platform.openai.com/docs)
- [Anthropic Claude API文档](https://docs.anthropic.com/)
- [Google Gemini API文档](https://ai.google.dev/docs)

### 学习资源
- [Prompt Engineering指南](https://www.promptingguide.ai/)
- [AI API最佳实践](https://github.com/openai/openai-cookbook)
- [成本优化策略](https://platform.openai.com/docs/guides/production-best-practices)

### 开发工具
- [Postman](https://www.postman.com/) - API测试工具
- [Insomnia](https://insomnia.rest/) - REST客户端
- [Python requests库](https://docs.python-requests.org/) - HTTP库

## 总结

本课时我们深入学习了AI模型API的实战应用，包括：

1. **理论基础**：HTTP协议、API认证、安全管理
2. **实战技能**：多个主流AI API的使用方法
3. **项目开发**：聊天机器人和多模态应用
4. **优化策略**：成本控制和错误处理

通过本课时的学习，学生应该能够：
- 独立调用和集成AI API
- 开发基础的AI应用程序
- 理解和实施成本优化策略
- 处理API调用中的常见问题

下一课时我们将学习AI辅助编程和Vibe Coding，探索AI如何改变软件开发的方式。