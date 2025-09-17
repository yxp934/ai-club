# 课时16：LaTeX学术文档写作入门

## 课程概述
- **课时时长**：120分钟（双课时）
- **目标学员**：高中AI社团成员（准备英才计划）
- **先修要求**：基础计算机操作能力
- **课程定位**：学术写作和科技文档排版基础

## 教学目标

### 知识目标
- 理解LaTeX的基本概念和优势
- 掌握LaTeX文档的基本结构
- 学会编写数学公式和科学符号
- 掌握图表、参考文献的基本用法

### 能力目标
- 能够创建简单的学术文档
- 能够排版数学公式和算法
- 能够制作科研报告和论文

### 素养目标
- 培养规范的学术写作习惯
- 建立专业的文档排版意识
- 为英才计划和科研做准备

## 时间安排（120分钟）

| 时间段 | 内容 | 教学方式 |
|--------|------|----------|
| 0-10分钟 | LaTeX介绍与环境搭建 | 演示+操作 |
| 10-30分钟 | 基础语法和文档结构 | 讲解+练习 |
| 30-60分钟 | 数学公式排版 | 演示+实践 |
| 60-70分钟 | 课间休息 | - |
| 70-90分钟 | 图表和列表 | 讲解+练习 |
| 90-105分钟 | 参考文献和引用 | 演示+实践 |
| 105-115分钟 | 综合项目：制作科研报告 | 实践 |
| 115-120分钟 | 总结与作业布置 | 讨论 |

---

## 第一部分：LaTeX基础入门（30分钟）

### 1.1 什么是LaTeX？

LaTeX是一个专业的文档排版系统，特别适合：
- 📚 学术论文和科研报告
- 🔢 数学公式和科学符号
- 📊 技术文档和书籍排版

**LaTeX vs Word对比**

| 特性 | LaTeX | Word |
|------|-------|------|
| 数学公式 | ⭐⭐⭐⭐⭐ 专业美观 | ⭐⭐⭐ 基本够用 |
| 排版质量 | ⭐⭐⭐⭐⭐ 出版级 | ⭐⭐⭐ 普通 |
| 学习曲线 | ⭐⭐ 需要学习 | ⭐⭐⭐⭐⭐ 简单 |
| 版本控制 | ⭐⭐⭐⭐⭐ 纯文本 | ⭐⭐ 二进制 |
| 跨平台 | ⭐⭐⭐⭐⭐ 完全兼容 | ⭐⭐⭐ 可能错位 |

### 1.2 环境搭建（10分钟动手）

#### 方案1：在线编辑器（推荐初学者）
```
1. 访问 Overleaf：https://www.overleaf.com
2. 注册免费账号
3. 创建新项目 → Blank Project
4. 开始编写
```

#### 方案2：本地安装
```bash
# Windows: 下载 MiKTeX
https://miktex.org/download

# Mac: 下载 MacTeX
brew install --cask mactex

# Linux: 安装 TeX Live
sudo apt-get install texlive-full
```

#### 方案3：VS Code + LaTeX插件
```bash
# 安装VS Code
# 安装LaTeX Workshop插件
# 配置编译器路径
```

### 1.3 第一个LaTeX文档（10分钟）

创建文件 `hello.tex`：

```latex
\documentclass[12pt]{article}  % 文档类型
\usepackage[UTF8]{ctex}        % 中文支持

\title{我的第一个LaTeX文档}
\author{AI社团成员}
\date{\today}

\begin{document}
\maketitle                      % 生成标题

\section{引言}
欢迎来到LaTeX的世界！这是我的第一个文档。

\section{为什么学习LaTeX}
\begin{itemize}
    \item 专业的数学公式排版
    \item 规范的学术写作格式
    \item 为英才计划做准备
\end{itemize}

\section{总结}
LaTeX让学术写作更专业！

\end{document}
```

**编译步骤**：
1. 保存文件为 `.tex` 格式
2. 点击编译按钮或使用命令：`pdflatex hello.tex`
3. 查看生成的PDF文件

---

## 第二部分：数学公式排版（30分钟）

### 2.1 行内公式

```latex
在物理学中，质能方程 $E = mc^2$ 是爱因斯坦最著名的公式。

勾股定理表示为 $a^2 + b^2 = c^2$。
```

### 2.2 行间公式

```latex
% 单行公式
\begin{equation}
    f(x) = ax^2 + bx + c
\end{equation}

% 多行对齐
\begin{align}
    (a+b)^2 &= a^2 + 2ab + b^2 \\
    (a-b)^2 &= a^2 - 2ab + b^2
\end{align}
```

### 2.3 常用数学符号

```latex
% 希腊字母
$\alpha, \beta, \gamma, \delta, \theta, \pi, \sigma, \omega$

% 上下标
$x^2, x_1, x^{10}, x_{ij}$

% 分数
$\frac{a}{b}, \frac{1}{2}, \frac{dy}{dx}$

% 根号
$\sqrt{2}, \sqrt[3]{8}, \sqrt{x^2 + y^2}$

% 求和与积分
$\sum_{i=1}^{n} i = \frac{n(n+1)}{2}$
$\int_{0}^{1} x^2 dx = \frac{1}{3}$

% 矩阵
$\begin{pmatrix}
    a & b \\
    c & d
\end{pmatrix}$

% 极限
$\lim_{x \to \infty} \frac{1}{x} = 0$
```

### 2.4 AI相关公式示例

```latex
% 神经网络激活函数
\section{神经网络中的数学}

Sigmoid函数：
\begin{equation}
    \sigma(x) = \frac{1}{1 + e^{-x}}
\end{equation}

ReLU函数：
\begin{equation}
    f(x) = \max(0, x) = 
    \begin{cases}
        x & \text{if } x > 0 \\
        0 & \text{otherwise}
    \end{cases}
\end{equation}

损失函数（MSE）：
\begin{equation}
    L = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
\end{equation}

反向传播中的梯度：
\begin{equation}
    \frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial w}
\end{equation}
```

### 2.5 算法排版

```latex
\usepackage{algorithm}
\usepackage{algorithmic}

\begin{algorithm}
\caption{梯度下降算法}
\begin{algorithmic}[1]
\REQUIRE 学习率$\alpha$，初始参数$\theta_0$
\ENSURE 优化后的参数$\theta$
\STATE 初始化 $\theta \leftarrow \theta_0$
\WHILE{未收敛}
    \STATE 计算梯度 $g \leftarrow \nabla_\theta J(\theta)$
    \STATE 更新参数 $\theta \leftarrow \theta - \alpha g$
\ENDWHILE
\RETURN $\theta$
\end{algorithmic}
\end{algorithm}
```

---

## 第三部分：图表和列表（20分钟）

### 3.1 插入图片

```latex
\usepackage{graphicx}

\begin{figure}[h]
    \centering
    \includegraphics[width=0.8\textwidth]{neural_network.png}
    \caption{神经网络结构图}
    \label{fig:nn}
\end{figure}

如图\ref{fig:nn}所示，这是一个三层神经网络。
```

### 3.2 创建表格

```latex
\begin{table}[h]
\centering
\caption{不同激活函数对比}
\begin{tabular}{|l|c|c|c|}
\hline
激活函数 & 公式 & 优点 & 缺点 \\
\hline
Sigmoid & $\frac{1}{1+e^{-x}}$ & 平滑 & 梯度消失 \\
ReLU & $\max(0,x)$ & 计算简单 & 死神经元 \\
Tanh & $\tanh(x)$ & 零中心 & 梯度消失 \\
\hline
\end{tabular}
\label{tab:activation}
\end{table}
```

### 3.3 列表环境

```latex
% 无序列表
\begin{itemize}
    \item Python编程
    \item 机器学习
    \item 深度学习
\end{itemize}

% 有序列表
\begin{enumerate}
    \item 数据预处理
    \item 模型训练
    \item 模型评估
\end{enumerate}

% 描述列表
\begin{description}
    \item[CNN] 卷积神经网络
    \item[RNN] 循环神经网络
    \item[GAN] 生成对抗网络
\end{description}
```

---

## 第四部分：参考文献和引用（15分钟）

### 4.1 简单引用

```latex
\begin{document}
根据文献\cite{lecun2015deep}，深度学习已经革新了AI领域。

\begin{thebibliography}{9}
\bibitem{lecun2015deep}
LeCun, Y., Bengio, Y., \& Hinton, G. (2015).
Deep learning. Nature, 521(7553), 436-444.
\end{thebibliography}
\end{document}
```

### 4.2 使用BibTeX

创建 `references.bib`：
```bibtex
@article{attention2017,
  title={Attention is all you need},
  author={Vaswani, Ashish and others},
  journal={NeurIPS},
  year={2017}
}

@book{goodfellow2016deep,
  title={Deep Learning},
  author={Goodfellow, Ian and Bengio, Yoshua and Courville, Aaron},
  year={2016},
  publisher={MIT Press}
}
```

在主文档中引用：
```latex
\bibliographystyle{plain}
\bibliography{references}
```

---

## 第五部分：综合项目实践（15分钟）

### 项目：制作AI研究报告

创建一个完整的研究报告，包含以下要素：

```latex
\documentclass[12pt]{article}
\usepackage[UTF8]{ctex}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{algorithm}
\usepackage{algorithmic}

\title{基于深度学习的图像分类研究}
\author{姓名 \\ AI社团}
\date{\today}

\begin{document}
\maketitle

\begin{abstract}
本研究使用卷积神经网络（CNN）进行图像分类，
在CIFAR-10数据集上达到了92\%的准确率。
\end{abstract}

\section{引言}
图像分类是计算机视觉的基础任务...

\section{方法}
\subsection{网络架构}
我们使用了改进的LeNet架构：

\begin{equation}
y = f(W_n \cdots f(W_2 \cdot f(W_1 \cdot x + b_1) + b_2) \cdots + b_n)
\end{equation}

\subsection{训练过程}
使用Adam优化器，学习率$\alpha = 0.001$...

\section{实验结果}
\begin{table}[h]
\centering
\caption{不同模型性能对比}
\begin{tabular}{|l|c|c|}
\hline
模型 & 准确率 & 训练时间 \\
\hline
LeNet & 85\% & 10min \\
AlexNet & 90\% & 30min \\
我们的模型 & 92\% & 25min \\
\hline
\end{tabular}
\end{table}

\section{结论}
实验表明，我们的改进方法有效提升了性能...

\end{document}
```

---

## 实用LaTeX技巧

### 1. 常用宏包

```latex
\usepackage{hyperref}    % 超链接
\usepackage{listings}    % 代码高亮
\usepackage{color}       % 颜色
\usepackage{subfigure}   % 子图
\usepackage{multirow}    % 合并单元格
```

### 2. 代码高亮

```latex
\usepackage{listings}
\usepackage{xcolor}

\lstset{
    language=Python,
    basicstyle=\ttfamily\small,
    keywordstyle=\color{blue},
    commentstyle=\color{green},
    numbers=left,
    numberstyle=\tiny\color{gray}
}

\begin{lstlisting}
import torch
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.pool = nn.MaxPool2d(2, 2)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        return x
\end{lstlisting}
```

### 3. 自定义命令

```latex
% 定义常用符号
\newcommand{\R}{\mathbb{R}}
\newcommand{\E}{\mathbb{E}}
\newcommand{\Var}{\text{Var}}

% 使用
$x \in \R^n$
$\E[X] = \mu$
$\Var(X) = \sigma^2$
```

---

## 课堂练习

### 练习1：基础文档（10分钟）
创建一个包含标题、作者、摘要和两个章节的文档。

### 练习2：数学公式（10分钟）
排版以下公式：
1. 二次方程求根公式
2. 正态分布概率密度函数
3. Softmax函数

### 练习3：综合应用（15分钟）
制作一个包含以下内容的迷你报告：
- 标题和摘要
- 一个数学公式
- 一个算法描述
- 一个数据表格
- 参考文献

---

## 常见问题解决

### 1. 中文显示问题
```latex
% 使用CTeX宏包
\usepackage[UTF8]{ctex}

% 或使用XeLaTeX编译
% 文件编码必须是UTF-8
```

### 2. 图片路径问题
```latex
% 使用相对路径
\includegraphics{./images/figure.png}

% 设置图片搜索路径
\graphicspath{{./images/}}
```

### 3. 公式编号问题
```latex
% 不需要编号
\begin{equation*}
    E = mc^2
\end{equation*}

% 自定义编号
\tag{2.1}
```

---

## 学习资源推荐

### 在线资源
1. **Overleaf教程**：https://www.overleaf.com/learn
2. **LaTeX WikiBook**：https://en.wikibooks.org/wiki/LaTeX
3. **数学符号查询**：http://detexify.kirelabs.org/

### 模板资源
1. **学术论文模板**：IEEE, ACM会议模板
2. **毕业论文模板**：各大学官方模板
3. **简历模板**：专业的学术简历

### 实用工具
1. **TableGenerator**：在线表格生成器
2. **Mathpix**：图片转LaTeX公式
3. **BibTeX生成器**：自动生成参考文献

---

## 课后作业

### 必做作业
1. 使用LaTeX制作一份个人简历（包含教育背景、项目经历、技能特长）
2. 将之前学习的一个算法用LaTeX排版（包含算法描述、伪代码、复杂度分析）

### 选做作业
1. 制作一份关于某个AI主题的研究报告（3-5页）
2. 尝试使用Beamer制作演示文稿

### 挑战任务
为英才计划准备一份研究计划书模板，包含：
- 研究背景
- 研究目标
- 研究方法
- 预期成果
- 时间规划
- 参考文献

---

## 总结

### 今日收获
- ✅ 掌握LaTeX基本语法和文档结构
- ✅ 学会排版数学公式和算法
- ✅ 能够制作专业的学术文档
- ✅ 为英才计划和科研做好准备

### LaTeX学习路线
```
入门 → 基础排版 → 数学公式 → 图表制作 → 
文献管理 → 高级排版 → 模板定制 → 学术写作
```

### 下节预告
将LaTeX与AI项目结合，制作专业的项目文档和研究报告。

---

## 附录：LaTeX速查表

### 文档结构
```latex
\documentclass{} → \begin{document} → 内容 → \end{document}
```

### 章节命令
```latex
\part{} → \chapter{} → \section{} → \subsection{} → \subsubsection{}
```

### 字体命令
```latex
\textbf{粗体} \textit{斜体} \underline{下划线} \texttt{等宽}
```

### 数学模式
```latex
$ ... $ 行内公式
\[ ... \] 行间公式
\begin{equation} ... \end{equation} 带编号
```

### 特殊字符
```latex
\% \$ \& \# \_ \{ \} \textbackslash
```

记住：**LaTeX让你的学术文档更专业！** 🎓