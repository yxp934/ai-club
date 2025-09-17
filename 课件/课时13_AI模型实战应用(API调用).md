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

### 🚀 开始前的热身 - 5分钟超简单示例

在正式学习之前，让我们先看一个超简单的例子，让大家直观感受AI API的魅力！

```python
# 超简单的第一次AI对话
import openai

# 设置API密钥(实际使用时替换为你的密钥)
openai.api_key = "sk-your-api-key-here"

# 创建客户端
client = openai.OpenAI()

# 发送一个简单问题
response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {"role": "user", "content": "你好，介绍一下你自己"}
    ]
)

# 获取回复
answer = response.choices[0].message.content
print(f"🤖 AI回复: {answer}")
```

**这就是一个完整的AI API调用！** 只需要几行代码，你就可以与AI进行对话。

**🎓 学习目标**：在今天的课程结束时，你将能够：
- 独立编写类似的API调用代码
- 理解每一行代码的作用
- 根据不同需求选择合适的AI模型
- 控制API调用成本

---

### 1.1 API概念与HTTP协议回顾（10分钟）

#### 什么是API？
🌏 API（Application Programming Interface，应用程序接口）就像是一个“翻译员”，帮助不同的软件之间进行沟通。

**🎭 生活化类比：**
想象你在餐厅点餐：
- 你（客户端）→ 服务员（API）→ 厨师（服务器）→ 菜品（数据）
- 你不需要知道厨师如何烹饪，只需要通过服务员点餐即可

**API工作原理：**
```
📱 你的程序 → 🌐 AI API → 🤖 AI模型 → 📊 智能结果
   ↑                                    ↓
发送问题                                返回答案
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

**基础安全提示**
```python
# 基础安全提示
security_tips = [
    "1. 永远不要在代码中硬编码API密钥",
    "2. 使用.env文件存储敏感信息",
    "3. 将.env添加到.gitignore文件中",
    "4. 定期检查API使用情况",
    "5. 设置合理的API调用限制"
]

print("🔒 API安全基础提示:")
for tip in security_tips:
    print(f"   {tip}")
```

---

## 第二部分：主流AI API实战（50分钟）

### 2.1 OpenAI API深度使用（20分钟）

#### 📚 Step 1: 环境搭建与基础配置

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

# 📞 Step 2: 第一次API调用 - 超简单示例
print("🎆 您的第一个AI API调用！")
client = OpenAIClient()
chat_helper = ChatCompletionHelper(client.client)

# 简单对话示例
print("\n🔍 简单对话测试:")
result = chat_helper.simple_chat("什么是人工智能？请用一句话回答")
print(f"🤖 AI回复: {result}")

# 📚 Step 3: 多轮对话进阶
print("\n💬 多轮对话测试:")
conversation = [
    {"role": "system", "content": "你是一个友好的Python编程导师。"},
    {"role": "user", "content": "如何创建一个列表？"},
    {"role": "assistant", "content": "在Python中，你可以使用方括号创建列表：my_list = [1, 2, 3]"},
    {"role": "user", "content": "如何向列表添加元素？"}
]
result = chat_helper.conversation_chat(conversation)
print(f"👨‍🏫 导师回复: {result}")

# 💡 新手小贴士
print("\n💡 新手小贴士:")
tips = [
    "1. 第一次调用可能较慢，这是正常的",
    "2. 如果遇到错误，检查API密钥是否正确",
    "3. 每个对话都会消耗一定token数量",
    "4. system role用来设定AI的角色和风格"
]
for tip in tips:
    print(f"   {tip}")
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

#### 📊 Step 4: Token计算与成本管理 - 学会省钱！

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
def simple_cost_tips():
    """简单的成本控制建议"""
    tips = {
        "1. 选择合适的模型": {
            "简单任务": "gpt-3.5-turbo (便宜)",
            "复杂任务": "gpt-4 (贵但质量高)",
            "中文任务": "百度文心一言 (本土化)"
        },
        "2. 简化提示词": {
            "原则": "去掉冗余的礼貌用语",
            "示例": "请详细说明 -> 说明"
        },
        "3. 批量处理": {
            "方法": "多个问题一起发送",
            "优势": "减少API调用次数"
        }
    }
    return tips

def optimize_prompt(prompt):
    """简单的提示词优化"""
    # 移除常见的冗余词语
    words_to_remove = ["请", "麻烦", "非常感谢", "谢谢"]
    
    optimized = prompt
    for word in words_to_remove:
        optimized = optimized.replace(word, "")
    
    return optimized.strip()

def batch_questions(questions):
    """将多个问题打包成一个批量请求"""
    if len(questions) <= 1:
        return questions[0] if questions else ""
    
    batch_prompt = "分别回答以下问题：\n"
    for i, question in enumerate(questions, 1):
        batch_prompt += f"{i}. {question}\n"
    
    return batch_prompt

# 使用示例
print("💰 简单成本控制建议:")
cost_tips = simple_cost_tips()
for tip, details in cost_tips.items():
    print(f"\n{tip}:")
    for key, value in details.items():
        print(f"  {key}: {value}")

# 提示词优化示例
original = "请你详细说明什么是机器学习，麻烦说得详细些，非常感谢！"
optimized = optimize_prompt(original)

print(f"\n🔄 提示词优化:")
print(f"原始：{original}")
print(f"优化：{optimized}")
print(f"节约字符：{len(original) - len(optimized)}个")

# 批量处理示例
questions = [
    "什么是Python编程语言？",
    "Python有哪些主要特点？",
    "Python适合做什么项目？"
]

batch_prompt = batch_questions(questions)
print(f"\n📦 批量处理示例:")
print(f"单独发送：{len(questions)}次API调用")
print(f"批量发送：1次API调用")
print(f"批量内容：\n{batch_prompt}")
```

### 4.2 简单错误处理（5分钟）

```python
def simple_error_handler(api_function, *args, **kwargs):
    """简单的API错误处理函数"""
    try:
        result = api_function(*args, **kwargs)
        return {"success": True, "data": result, "error": None}
    except Exception as e:
        print(f"❌ API调用失败: {e}")
        return {"success": False, "data": None, "error": str(e)}

def retry_api_call(api_function, max_retries=3, *args, **kwargs):
    """带重试的API调用"""
    for attempt in range(max_retries):
        try:
            result = api_function(*args, **kwargs)
            if attempt > 0:
                print(f"✅ 第{attempt + 1}次尝试成功")
            return result
        except Exception as e:
            print(f"⚠️  第{attempt + 1}次尝试失败: {e}")
            if attempt == max_retries - 1:
                print(f"❌ 所有尝试都失败了")
                raise e
            else:
                import time
                time.sleep(1)  # 等待1秒后重试

# 使用示例
def test_openai_call():
    """测试OpenAI API调用"""
    client = OpenAIClient()
    chat_helper = ChatCompletionHelper(client.client)
    return chat_helper.simple_chat("你好，介绍一下Python")

# 安全调用示例
print("📞 测试安全API调用:")
result = simple_error_handler(test_openai_call)
if result["success"]:
    print(f"✅ 调用成功: {result['data'][:100]}...")
else:
    print(f"❌ 调用失败: {result['error']}")

# 重试调用示例
print("\n🔄 测试重试机制:")
try:
    result = retry_api_call(test_openai_call, max_retries=2)
    print(f"✅ 最终成功: {result[:50]}...")
except Exception as e:
    print(f"❌ 最终失败: {e}")
```

---

## 🎨 课堂互动与实践环节

### 🗺️ 互动环节 1: API密钥配置挑战（5分钟）
**🎯 目标**: 让每个人都成功配置API密钥

**👥 小组任务** (每组2-3人):
1. **第一步**: 创建.env文件，每个小组共享一个API密钥
2. **第二步**: 编写密钥验证函数，看哪个组最快完成
3. **第三步**: 测试API连接，成功后举手示意

**🏆 奖励**: 第一个完成的小组获得“配置大师”称号！

### 🤖 互动环节 2: AI对话章台（15分钟）
**🎯 目标**: 每人都能创建自己的AI助手

**🎆 个人挑战**:
1. **初级**: 实现一个简单的聊天机器人
2. **中级**: 添加角色设定功能（如编程导师、英语老师等）
3. **高级**: 实现多轮对话记忆

**🎙️ 展示时间**: 完成后请志愿者展示你的AI助手！

### 📊 互动环节 3: 成本控制游戏（5分钟）
**🎯 目标**: 学会省钱使用AI API

**🎲 游戏规则**:
- 每个小组有 $1 的虚拟预算
- 需要完成以下任务而不超预算：
  1. 翻译一段文字
  2. 写一个简单函数
  3. 解释一个概念

**🥇 获胜条件**: 用最少token完成所有任务的小组获胜！

### 🎤 课堂问答与讨论

**🤔 思考问题**:
1. 为什么不同的AI模型价格不同？
2. 在什么情况下你会选择GPT-4而不GPT-3.5？
3. 如何让AI更好地理解你的需求？

**🗣️ 小组讨论** (3分钟):
- 每组选择一个问题进行讨论
- 准备分享你们的观点

**🎙️ 全班分享** (5分钟):
- 每组派代表分享讨论结果
- 老师总结和点评

## 课后作业

### 🏠 课后作业 - 选择你的难度！

#### 🌱 基础级作业 (适合初学者)
1. **个人 AI 助手**: 创建一个简单的命令行 AI 助手
   - 支持基础对话功能
   - 能够保存对话历史
   - 添加简单的成本统计

2. **API 比较器**: 比较不同 AI API 的表现
   - 对同一个问题调用 OpenAI、Claude、Gemini
   - 比较回答质量和响应速度
   - 统计成本差异

#### 🌳 进阶级作业 (有一定基础)
1. **智能学习伙伴**: 根据学科特点创建专门的 AI 导师
   - 数学题解答机器人
   - 英语作文修改助手
   - Python 代码复习工具

2. **多模态内容生成器**: 结合文本和图像 API
   - 输入主题，生成文章 + 配图
   - 支持不同风格的内容生成
   - 添加成本控制和质量评估

#### 🚀 挑战级作业 (喜欢挑战的同学)
1. **AI 学习管家**: 为班级开发一个 AI 学习系统
   - 学生可以提问，系统智能回答
   - 能够生成个性化的学习计划
   - 支持知识点收藏和复习提醒

2. **成本优化平台**: 开发一个智能的 API 成本管理工具
   - 自动选择最经济的 AI 模型
   - 提供实时成本监控和报告
   - 支持多用户和项目管理

#### 🏆 加分项目 (可选)
- **开源贡献**: 将你的作业发布到 GitHub，并撰写详细的 README
- **技术博客**: 写一篇关于 AI API 使用经验的技术文章
- **同伴教学**: 帮助其他同学完成作业，并记录教学过程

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