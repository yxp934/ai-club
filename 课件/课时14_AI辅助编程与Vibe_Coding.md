# 课时14：AI辅助编程与Vibe Coding

## 课程信息
- **课时时长**：120分钟
- **课程类型**：实践操作课
- **难度等级**：初级
- **先修要求**：基本计算机操作，了解编程概念

## 学习目标
通过本课程学习，学生将能够：
1. 掌握现代AI编程工具的安装和基本使用
2. 理解Vibe Coding的核心理念
3. 学会使用自然语言与AI工具交互
4. 能够快速上手Claude Code和Cursor进行编程
5. 完成一个简单的编程任务演示

---

## 第一部分：AI编程工具快速上手（40分钟）

### 1.1 必备工具安装指南（20分钟）

#### 步骤1：安装Node.js和npm

Node.js是现代编程工具的基础环境，我们先来安装它：

**Windows系统安装：**
1. 访问官网：https://nodejs.org/
2. 下载LTS版本（推荐18.x或更新版本）
3. 运行安装程序，一路点击"下一步"
4. 打开命令提示符，输入以下命令验证：
```bash
# 检查Node.js版本
node --version

# 检查npm版本  
npm --version
```

**macOS系统安装：**
```bash
# 使用Homebrew安装（推荐）
brew install node

# 或直接从官网下载安装包
# https://nodejs.org/
```

**安装成功标志：**
看到类似以下输出说明安装成功：
```bash
$ node --version
v18.17.0
$ npm --version
9.6.7
```

#### 步骤2：安装Claude Code

Claude Code是Anthropic公司推出的AI编程助手工具。

**安装方法：**
```bash
# 使用npm全局安装Claude Code
npm install -g claude-code

# 验证安装是否成功
claude-code --version
```

**初次设置：**
1. 获取API密钥：访问 https://console.anthropic.com/
2. 注册并创建API密钥
3. 配置Claude Code：
```bash
# 设置API密钥
claude-code config set api-key "你的API密钥"

# 测试连接
claude-code test
```

**基本使用方法：**
```bash
# 在项目目录中启动Claude Code
claude-code start

# 或者直接与Claude对话
claude-code chat "帮我创建一个简单的Python计算器"
```

#### 步骤3：下载并安装Cursor

Cursor是一个专为AI编程设计的现代代码编辑器。

**下载安装：**

**Windows系统：**
1. 访问官网：https://www.cursor.so/
2. 点击"Download for Windows"
3. 下载完成后运行安装程序
4. 选择安装目录，点击"Install"

**macOS系统：**
1. 访问官网：https://www.cursor.so/
2. 点击"Download for Mac"
3. 下载完成后打开.dmg文件
4. 将Cursor拖拽到Applications文件夹

**Linux系统：**
```bash
# Ubuntu/Debian
wget https://cursor.so/linux/cursor.deb
sudo dpkg -i cursor.deb

# 或使用snap安装
sudo snap install cursor
```

**首次启动设置：**
1. 打开Cursor应用
2. 选择主题（推荐Dark Theme）
3. 导入VS Code设置（可选）
4. 登录或创建Cursor账户
5. 选择订阅计划（有免费版本）

**验证安装成功：**
- 成功打开Cursor界面
- 看到左侧文件浏览器
- 底部状态栏显示"Cursor"

### 1.2 基本使用演示（20分钟）

#### 演示1：使用Claude Code创建简单程序

**任务：创建一个简单的待办事项管理器**

```bash
# 1. 创建项目目录
mkdir my-todo-app
cd my-todo-app

# 2. 启动Claude Code
claude-code start
```

**与Claude Code对话示例：**
```
用户: "帮我创建一个Python待办事项管理器，可以添加、显示和删除任务"

Claude Code回复: "我来帮你创建一个简单的待办事项管理器..."
[自动生成todo_manager.py文件]
```

#### 演示2：使用Cursor进行交互式编程

**打开Cursor并创建新项目：**

1. **启动Cursor** → 点击"New File"
2. **保存文件** → 命名为`calculator.py`
3. **使用AI助手** → 按下`Ctrl+K`（Windows）或`Cmd+K`（Mac）
4. **输入需求**：
```
请创建一个简单的计算器类，支持加减乘除四种运算
```

**Cursor会自动生成：**
```python
class Calculator:
    def add(self, a, b):
        return a + b
    
    def subtract(self, a, b):
        return a - b
    
    def multiply(self, a, b):
        return a * b
    
    def divide(self, a, b):
        if b != 0:
            return a / b
        else:
            return "错误：除数不能为0"

# 使用示例
calc = Calculator()
print(calc.add(5, 3))      # 输出: 8
print(calc.divide(10, 2))  # 输出: 5.0
```

### 1.3 环境配置与工具安装（10分钟）

```python
# 开发环境配置脚本
class DevelopmentEnvironmentSetup:
    def __init__(self):
        self.required_tools = {
            "IDE": ["VS Code", "Cursor", "PyCharm"],
            "AI_Extensions": ["GitHub Copilot", "Tabnine", "CodeGPT"],
            "Python_Tools": ["Python 3.9+", "pip", "virtualenv"],
            "Version_Control": ["Git", "GitHub CLI"]
        }
    
    def setup_vscode_with_ai(self):
        """VS Code + AI工具配置指南"""
        setup_commands = [
            "# 1. 安装VS Code",
            "# 下载地址：https://code.visualstudio.com/",
            "",
            "# 2. 安装必要扩展",
            "code --install-extension github.copilot",
            "code --install-extension ms-python.python",
            "code --install-extension ms-vscode.vscode-json",
            "",
            "# 3. 配置GitHub Copilot",
            "# Ctrl+Shift+P -> GitHub Copilot: Sign In",
            "",
            "# 4. 创建项目工作空间",
            "mkdir ai-coding-workspace",
            "cd ai-coding-workspace",
            "python -m venv venv",
            "source venv/bin/activate  # Windows: venv\\Scripts\\activate",
            "",
            "# 5. 安装常用Python包",
            "pip install requests numpy pandas flask fastapi"
        ]
        
        return "\n".join(setup_commands)
    
    def setup_cursor_ide(self):
        """Cursor IDE安装和配置"""
        instructions = """
        Cursor IDE设置步骤：
        
        1. 下载安装Cursor
           - 访问：https://www.cursor.so/
           - 下载对应操作系统版本
           - 安装并启动
        
        2. 账户设置
           - 创建Cursor账户
           - 选择合适的订阅计划
           - 登录并激活AI功能
        
        3. 基础配置
           - 设置主题和字体
           - 配置快捷键（推荐Ctrl+K为AI对话）
           - 导入现有项目或创建新项目
        
        4. AI功能测试
           - 使用Ctrl+K测试AI对话
           - 尝试代码生成和解释功能
           - 熟悉多文件上下文理解
        """
        
        return instructions
    
    def create_project_template(self):
        """创建AI辅助开发项目模板"""
        project_structure = {
            "project_root/": {
                "src/": {
                    "__init__.py": "",
                    "main.py": "# 主程序文件",
                    "utils.py": "# 工具函数",
                    "config.py": "# 配置文件"
                },
                "tests/": {
                    "__init__.py": "",
                    "test_main.py": "# 主程序测试"
                },
                "docs/": {
                    "README.md": "# 项目说明文档",
                    "ai_prompts.md": "# AI提示词库"
                },
                "requirements.txt": "# 依赖包列表",
                ".gitignore": "# Git忽略文件",
                "ai_config.json": "# AI工具配置"
            }
        }
        
        return project_structure
```

---

## 第二部分：Vibe Coding理念与实践（40分钟）

### 2.1 什么是Vibe Coding？（15分钟）

**Vibe Coding是什么？**

Vibe Coding是一种全新的编程方式，它让你可以用自然语言来"感受"和描述你想要的程序，然后让AI工具帮你实现。

**核心理念：**

1. **用说话代替敲代码** - 告诉AI你想要什么，而不是如何实现
2. **快速从想法到产品** - 几分钟内从概念变成可运行的程序
3. **人机协作编程** - 你负责创意，AI负责实现

**举个例子：**

**传统方式：**
```
1. 我要做个计算器
2. 研究用什么语言（Python？JavaScript？）
3. 设计界面布局
4. 写HTML代码
5. 写CSS样式
6. 写JavaScript逻辑
7. 调试各种bug
8. 测试所有功能
```

**Vibe Coding方式：**
```
1. 告诉AI："做个计算器，要好看，能算加减乘除"
2. AI生成完整代码
3. 看效果，提出改进："按钮大一点，颜色换成蓝色"
4. AI立即修改
5. 完成！
```

### 2.2 如何与AI对话编程（15分钟）

**关键技巧：说清楚你想要什么**

#### 好的描述 vs 差的描述

**❌ 差的描述：**
- "做个游戏"
- "写个程序"
- "帮我做个网站"

**✅ 好的描述：**
- "做个猜数字游戏，电脑随机选1-100的数字，用户猜，提示大了小了"
- "写个学生管理程序，能添加学生信息、查询成绩、计算平均分"
- "做个个人简历网站，有照片、自我介绍、技能展示、联系方式"

#### 实用的描述模板

**1. 功能描述模板：**
```
创建一个[什么东西]，需要有[功能1]、[功能2]、[功能3]
```

**例子：**
```
创建一个简单的记账本，需要有添加支出、查看历史、计算总花费
```

**2. 场景描述模板：**
```
我想要[在什么情况下]能够[做什么事情]，最终实现[什么目标]
```

**例子：**
```
我想要在上课时能够快速记笔记，最终实现整理和复习功能
### 2.3 课堂实践：创建你的第一个AI程序（10分钟）

**现在轮到你了！**

让我们一起用Vibe Coding的方式创建一个简单的程序。

#### 实践任务选择（任选一个）：

**选项1：个人名片生成器**
```
用自然语言告诉AI：
"创建一个个人名片网页，输入姓名、专业、邮箱、电话，
自动生成好看的名片样式，可以保存为图片"
```

**选项2：简单密码生成器**
```
用自然语言告诉AI：
"做个密码生成器，可以选择密码长度，包含大小写字母、
数字、特殊符号，一键生成安全密码"
```

**选项3：课程表管理器**
```
用自然语言告诉AI：
"做个课程表管理工具，可以添加课程名称、时间、教室，
显示今天的课程，提醒下节课信息"
```

#### 实践步骤：

1. **选择工具**：打开Cursor或启动Claude Code
2. **描述需求**：用上面学到的技巧描述你想要的功能
3. **观察生成**：看AI如何生成代码
4. **测试运行**：运行生成的程序看效果
5. **提出修改**：如果有不满意的地方，告诉AI怎么改进

---

## 第三部分：课堂总结与作业（40分钟）

### 3.1 今天学到了什么（15分钟）

**核心内容回顾：**

1. **工具安装**：
   - 安装了Node.js和npm
   - 学会了Claude Code的安装和配置
   - 下载并设置了Cursor编辑器

2. **Vibe Coding理念**：
   - 用自然语言描述程序需求
   - 让AI生成代码实现
   - 快速从想法到原型

3. **与AI对话技巧**：
   - 描述要具体明确
   - 使用功能模板和场景模板
   - 不断迭代优化

### 3.2 课堂练习（15分钟）

**小组练习：**
每个小组选择一个简单项目，用Vibe Coding方式实现：

1. **天气查询小工具** - 输入城市显示天气
2. **简单计算器** - 网页版四则运算
3. **随机句子生成器** - 生成励志或有趣的句子
4. **颜色调色板** - 点击生成随机颜色组合

**练习要求：**
- 用自然语言描述需求
- 让AI生成初版代码
- 测试运行看效果
- 提出改进意见

### 3.3 作业与下期预告（10分钟）

**本周作业：**

1. **工具熟悉作业**：
   - 在家完成Claude Code和Cursor的安装
   - 尝试用AI创建一个个人感兴趣的小程序
   - 记录使用过程中的问题和心得

2. **创意项目作业**：
   - 想一个解决生活中小问题的程序创意
   - 用学到的描述技巧写出需求描述
   - 下节课分享你的创意和实现过程

**下期预告：课时15 - 全栈开发基础与项目管理**
- Git版本控制
- 团队协作开发
- 期末项目规划
- 云服务部署

**课前准备：**
1. 安装Git
2. 注册GitHub账户
3. 思考期末项目想法

---

## 课件资源和参考链接

### 下载链接
- **Node.js官网**：https://nodejs.org/
- **Cursor编辑器**：https://www.cursor.so/
- **Anthropic Console**：https://console.anthropic.com/

### 学习资源
- **AI编程入门教程**：推荐B站相关视频
- **自然语言编程技巧**：推荐阅读相关博客文章
- **编程实践项目**：GitHub上的初学者项目

---

**课件制作时间**：2024年课时14优化版
**适用对象**：高中生AI社团成员  
**优化重点**：简化工具使用，突出实践操作
**课件版本**：v2.0 简化版
