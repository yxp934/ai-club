# 课时10：卷积神经网络(CNN)（重写草稿，待审）

## 学习目标（Learning Objectives）
- 理解卷积神经网络的基本原理和优势
- 掌握卷积层、池化层的工作机制
- 学会CNN在图像识别中的应用
- 了解经典CNN架构（LeNet、AlexNet等）
- 能够实现简单的CNN模型

## 第一部分：从全连接到卷积——为什么需要CNN？

### 1.1 传统神经网络处理图像的问题

想象你要用传统的全连接神经网络识别一张32×32像素的彩色图片：

```python
import numpy as np
import matplotlib.pyplot as plt

# 传统方法的问题演示
def traditional_nn_problems():
    """演示传统神经网络处理图像的问题"""
    
    # 一张32x32的彩色图片
    image_height, image_width, channels = 32, 32, 3
    total_pixels = image_height * image_width * channels
    
    print("=== 传统神经网络处理图像的挑战 ===")
    print(f"图像尺寸: {image_height}×{image_width}×{channels}")
    print(f"总像素数: {total_pixels}")
    
    # 如果隐藏层有1000个神经元
    hidden_neurons = 1000
    weights_needed = total_pixels * hidden_neurons
    
    print(f"第一层权重数量: {weights_needed:,}")
    print(f"参数量级: {weights_needed / 1e6:.1f}M")
    
    # 更大图像的情况
    large_image = 224 * 224 * 3  # ImageNet标准尺寸
    large_weights = large_image * hidden_neurons
    print(f"\n如果是224×224图像:")
    print(f"第一层权重数量: {large_weights:,}")
    print(f"参数量级: {large_weights / 1e6:.1f}M")
    
    print("\n问题总结:")
    print("1. 参数数量爆炸 → 内存需求巨大")
    print("2. 容易过拟合 → 需要大量数据")
    print("3. 忽略空间结构 → 丢失位置信息")
    print("4. 计算复杂度高 → 训练缓慢")

traditional_nn_problems()
```

### 1.2 卷积神经网络的核心思想

CNN通过三个关键思想解决了这些问题：

**1. 局部连接（Local Connectivity）**
- 每个神经元只连接输入的一小块区域
- 模拟人类视觉系统的感受野

**2. 权重共享（Weight Sharing）**
- 同一个特征检测器在整个图像上使用
- 大大减少参数数量

**3. 平移不变性（Translation Invariance）**
- 无论特征出现在图像的哪个位置都能检测到
- 提高模型的泛化能力

```python
def cnn_advantages_demo():
    """演示CNN的优势"""
    
    print("=== CNN vs 传统神经网络 ===")
    
    # 假设使用3x3卷积核
    kernel_size = 3
    num_filters = 32
    
    # CNN参数计算
    cnn_params_per_filter = kernel_size * kernel_size * 3  # 3个颜色通道
    total_cnn_params = cnn_params_per_filter * num_filters
    
    print(f"CNN方法:")
    print(f"卷积核大小: {kernel_size}×{kernel_size}")
    print(f"滤波器数量: {num_filters}")
    print(f"总参数数量: {total_cnn_params}")
    
    # 对比传统方法
    traditional_params = 32 * 32 * 3 * 1000  # 前面计算的结果
    
    print(f"\n参数数量对比:")
    print(f"传统方法: {traditional_params:,}")
    print(f"CNN方法: {total_cnn_params:,}")
    print(f"减少倍数: {traditional_params / total_cnn_params:.0f}倍")

cnn_advantages_demo()
```

## 第二部分：卷积操作详解

### 2.1 什么是卷积？

卷积是CNN的核心操作，它用一个小的滤波器（卷积核）在输入图像上滑动：

```python
def convolution_demo():
    """演示卷积操作"""
    
    # 创建一个简单的5x5输入图像
    input_image = np.array([
        [1, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0]
    ])
    
    # 定义一个3x3的边缘检测卷积核
    edge_kernel = np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ])
    
    print("=== 卷积操作演示 ===")
    print("输入图像 (5×5):")
    print(input_image)
    print("\n边缘检测卷积核 (3×3):")
    print(edge_kernel)
    
    # 手动计算卷积
    def manual_convolution(image, kernel):
        """手动实现卷积操作"""
        img_h, img_w = image.shape
        ker_h, ker_w = kernel.shape
        
        # 输出尺寸
        out_h = img_h - ker_h + 1
        out_w = img_w - ker_w + 1
        
        output = np.zeros((out_h, out_w))
        
        for i in range(out_h):
            for j in range(out_w):
                # 提取对应区域
                region = image[i:i+ker_h, j:j+ker_w]
                # 元素相乘并求和
                output[i, j] = np.sum(region * kernel)
        
        return output
    
    # 执行卷积
    result = manual_convolution(input_image, edge_kernel)
    
    print("\n卷积结果 (3×3):")
    print(result)
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(input_image, cmap='gray')
    axes[0].set_title('输入图像')
    axes[0].axis('off')
    
    axes[1].imshow(edge_kernel, cmap='RdBu')
    axes[1].set_title('卷积核')
    axes[1].axis('off')
    
    axes[2].imshow(result, cmap='gray')
    axes[2].set_title('卷积结果')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return result

convolution_result = convolution_demo()
```

### 2.2 不同类型的卷积核

不同的卷积核可以检测不同的特征：

```python
def different_kernels_demo():
    """演示不同卷积核的效果"""
    
    # 定义各种卷积核
    kernels = {
        '边缘检测': np.array([
            [-1, -1, -1],
            [-1,  8, -1],
            [-1, -1, -1]
        ]),
        
        '垂直边缘': np.array([
            [-1, 0, 1],
            [-1, 0, 1],
            [-1, 0, 1]
        ]),
        
        '水平边缘': np.array([
            [-1, -1, -1],
            [ 0,  0,  0],
            [ 1,  1,  1]
        ]),
        
        '模糊': np.array([
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1]
        ]) / 9,
        
        '锐化': np.array([
            [ 0, -1,  0],
            [-1,  5, -1],
            [ 0, -1,  0]
        ])
    }
    
    print("=== 不同卷积核的作用 ===")
    for name, kernel in kernels.items():
        print(f"\n{name}卷积核:")
        print(kernel)
        print(f"作用: 检测{name}特征")

different_kernels_demo()
```

### 2.3 卷积的重要参数

```python
def convolution_parameters():
    """解释卷积的重要参数"""
    
    print("=== 卷积操作的重要参数 ===")
    
    # 1. 步长 (Stride)
    print("\n1. 步长 (Stride):")
    print("   - 步长=1: 卷积核每次移动1个像素")
    print("   - 步长=2: 卷积核每次移动2个像素")
    print("   - 更大步长 → 输出尺寸更小")
    
    # 2. 填充 (Padding)
    print("\n2. 填充 (Padding):")
    print("   - 无填充: 输出尺寸 = 输入尺寸 - 卷积核尺寸 + 1")
    print("   - 零填充: 在输入周围添加0")
    print("   - 'SAME'填充: 保持输出尺寸与输入相同")
    print("   - 'VALID'填充: 不添加填充")
    
    # 3. 深度 (Depth)
    print("\n3. 深度/通道数:")
    print("   - 输入深度: 彩色图像通常是3(RGB)")
    print("   - 输出深度: 等于滤波器数量")
    print("   - 每个滤波器产生一个特征图")
    
    # 计算输出尺寸的公式
    def calculate_output_size(input_size, kernel_size, stride, padding):
        return (input_size + 2 * padding - kernel_size) // stride + 1
    
    print("\n输出尺寸计算示例:")
    input_size = 32
    kernel_size = 3
    stride = 1
    padding = 1
    
    output_size = calculate_output_size(input_size, kernel_size, stride, padding)
    print(f"输入: {input_size}×{input_size}")
    print(f"卷积核: {kernel_size}×{kernel_size}")
    print(f"步长: {stride}, 填充: {padding}")
    print(f"输出: {output_size}×{output_size}")

convolution_parameters()
```

## 第三部分：池化层（Pooling Layer）

### 3.1 池化的作用

池化层用于减少特征图的尺寸，同时保留重要信息：

```python
def pooling_demo():
    """演示池化操作"""
    
    # 创建一个示例特征图
    feature_map = np.array([
        [1, 3, 2, 4],
        [5, 6, 1, 2],
        [3, 2, 4, 1],
        [1, 4, 3, 5]
    ])
    
    print("=== 池化操作演示 ===")
    print("输入特征图 (4×4):")
    print(feature_map)
    
    # 最大池化
    def max_pooling(input_map, pool_size=2, stride=2):
        """实现最大池化"""
        h, w = input_map.shape
        out_h = (h - pool_size) // stride + 1
        out_w = (w - pool_size) // stride + 1
        
        output = np.zeros((out_h, out_w))
        
        for i in range(out_h):
            for j in range(out_w):
                start_i = i * stride
                start_j = j * stride
                pool_region = input_map[start_i:start_i+pool_size, 
                                      start_j:start_j+pool_size]
                output[i, j] = np.max(pool_region)
        
        return output
    
    # 平均池化
    def avg_pooling(input_map, pool_size=2, stride=2):
        """实现平均池化"""
        h, w = input_map.shape
        out_h = (h - pool_size) // stride + 1
        out_w = (w - pool_size) // stride + 1
        
        output = np.zeros((out_h, out_w))
        
        for i in range(out_h):
            for j in range(out_w):
                start_i = i * stride
                start_j = j * stride
                pool_region = input_map[start_i:start_i+pool_size, 
                                      start_j:start_j+pool_size]
                output[i, j] = np.mean(pool_region)
        
        return output
    
    # 执行池化
    max_result = max_pooling(feature_map)
    avg_result = avg_pooling(feature_map)
    
    print("\n最大池化结果 (2×2):")
    print(max_result)
    
    print("\n平均池化结果 (2×2):")
    print(avg_result)
    
    print("\n池化的作用:")
    print("1. 降维: 4×4 → 2×2")
    print("2. 减少参数: 参数量减少75%")
    print("3. 增强不变性: 对小的位移更鲁棒")
    print("4. 扩大感受野: 每个输出对应更大的输入区域")

pooling_demo()
```

## 第四部分：完整的CNN架构

### 4.1 典型CNN结构

```python
class SimpleCNN:
    """简单的CNN实现"""
    
    def __init__(self):
        print("=== 简单CNN架构 ===")
        print("输入层: 32×32×3 (彩色图像)")
        print("卷积层1: 32个3×3滤波器 → 32×32×32")
        print("池化层1: 2×2最大池化 → 16×16×32")
        print("卷积层2: 64个3×3滤波器 → 16×16×64")
        print("池化层2: 2×2最大池化 → 8×8×64")
        print("展平层: 8×8×64 → 4096")
        print("全连接层1: 4096 → 128")
        print("全连接层2: 128 → 10 (分类数)")
        
    def calculate_parameters(self):
        """计算参数数量"""
        print("\n=== 参数数量计算 ===")
        
        # 卷积层1: 3×3×3×32 + 32(偏置)
        conv1_params = 3 * 3 * 3 * 32 + 32
        print(f"卷积层1参数: {conv1_params}")
        
        # 卷积层2: 3×3×32×64 + 64(偏置)
        conv2_params = 3 * 3 * 32 * 64 + 64
        print(f"卷积层2参数: {conv2_params}")
        
        # 全连接层1: 4096×128 + 128(偏置)
        fc1_params = 4096 * 128 + 128
        print(f"全连接层1参数: {fc1_params}")
        
        # 全连接层2: 128×10 + 10(偏置)
        fc2_params = 128 * 10 + 10
        print(f"全连接层2参数: {fc2_params}")
        
        total_params = conv1_params + conv2_params + fc1_params + fc2_params
        print(f"总参数数量: {total_params:,}")
        
        return total_params

# 创建CNN并分析
cnn = SimpleCNN()
total_params = cnn.calculate_parameters()
```

### 4.2 使用Python实现简单CNN

```python
import numpy as np

class ConvolutionalLayer:
    """卷积层实现"""
    
    def __init__(self, num_filters, filter_size, input_channels):
        self.num_filters = num_filters
        self.filter_size = filter_size
        self.input_channels = input_channels
        
        # 初始化滤波器权重
        self.filters = np.random.randn(
            num_filters, input_channels, filter_size, filter_size
        ) * 0.1
        
        self.biases = np.zeros(num_filters)
    
    def forward(self, input_data):
        """前向传播"""
        self.input_data = input_data
        batch_size, channels, height, width = input_data.shape
        
        # 计算输出尺寸
        output_height = height - self.filter_size + 1
        output_width = width - self.filter_size + 1
        
        # 初始化输出
        output = np.zeros((batch_size, self.num_filters, output_height, output_width))
        
        # 执行卷积
        for b in range(batch_size):
            for f in range(self.num_filters):
                for i in range(output_height):
                    for j in range(output_width):
                        # 提取输入区域
                        region = input_data[b, :, i:i+self.filter_size, j:j+self.filter_size]
                        # 卷积操作
                        output[b, f, i, j] = np.sum(region * self.filters[f]) + self.biases[f]
        
        return output

class MaxPoolingLayer:
    """最大池化层实现"""
    
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
    
    def forward(self, input_data):
        """前向传播"""
        batch_size, channels, height, width = input_data.shape
        
        # 计算输出尺寸
        output_height = (height - self.pool_size) // self.stride + 1
        output_width = (width - self.pool_size) // self.stride + 1
        
        # 初始化输出
        output = np.zeros((batch_size, channels, output_height, output_width))
        
        # 执行池化
        for b in range(batch_size):
            for c in range(channels):
                for i in range(output_height):
                    for j in range(output_width):
                        start_i = i * self.stride
                        start_j = j * self.stride
                        pool_region = input_data[b, c, 
                                               start_i:start_i+self.pool_size,
                                               start_j:start_j+self.pool_size]
                        output[b, c, i, j] = np.max(pool_region)
        
        return output

# 测试CNN层
print("=== 测试CNN层 ===")

# 创建测试数据 (1个样本, 3通道, 8×8图像)
test_input = np.random.randn(1, 3, 8, 8)
print(f"输入形状: {test_input.shape}")

# 卷积层
conv_layer = ConvolutionalLayer(num_filters=16, filter_size=3, input_channels=3)
conv_output = conv_layer.forward(test_input)
print(f"卷积后形状: {conv_output.shape}")

# 池化层
pool_layer = MaxPoolingLayer(pool_size=2, stride=2)
pool_output = pool_layer.forward(conv_output)
print(f"池化后形状: {pool_output.shape}")
```

## 第五部分：经典CNN架构

### 5.1 LeNet-5 (1998)

LeNet-5是最早成功的CNN架构之一：

```python
def lenet5_architecture():
    """LeNet-5架构介绍"""
    
    print("=== LeNet-5 架构 (1998) ===")
    print("用途: 手写数字识别")
    print("输入: 32×32灰度图像")
    print()
    print("网络结构:")
    print("1. 卷积层C1: 6个5×5滤波器 → 28×28×6")
    print("2. 池化层S2: 2×2平均池化 → 14×14×6")
    print("3. 卷积层C3: 16个5×5滤波器 → 10×10×16")
    print("4. 池化层S4: 2×2平均池化 → 5×5×16")
    print("5. 卷积层C5: 120个5×5滤波器 → 1×1×120")
    print("6. 全连接F6: 120 → 84")
    print("7. 输出层: 84 → 10")
    print()
    print("特点:")
    print("- 使用平均池化")
    print("- 激活函数为tanh")
    print("- 参数量约60K")

lenet5_architecture()
```

### 5.2 AlexNet (2012)

AlexNet开启了深度学习的新时代：

```python
def alexnet_architecture():
    """AlexNet架构介绍"""
    
    print("\n=== AlexNet 架构 (2012) ===")
    print("用途: ImageNet图像分类")
    print("输入: 224×224×3彩色图像")
    print()
    print("网络结构:")
    print("1. 卷积层1: 96个11×11滤波器, 步长4 → 55×55×96")
    print("2. 池化层1: 3×3最大池化, 步长2 → 27×27×96")
    print("3. 卷积层2: 256个5×5滤波器 → 27×27×256")
    print("4. 池化层2: 3×3最大池化, 步长2 → 13×13×256")
    print("5. 卷积层3: 384个3×3滤波器 → 13×13×384")
    print("6. 卷积层4: 384个3×3滤波器 → 13×13×384")
    print("7. 卷积层5: 256个3×3滤波器 → 13×13×256")
    print("8. 池化层3: 3×3最大池化, 步长2 → 6×6×256")
    print("9. 全连接1: 9216 → 4096")
    print("10. 全连接2: 4096 → 4096")
    print("11. 输出层: 4096 → 1000")
    print()
    print("创新点:")
    print("- 使用ReLU激活函数")
    print("- 使用Dropout防止过拟合")
    print("- 数据增强技术")
    print("- GPU并行训练")
    print("- 参数量约60M")

alexnet_architecture()
```

## 课堂总结

### 今天学到的核心概念

1. **卷积操作**：用滤波器检测局部特征
2. **池化操作**：降维并增强不变性
3. **CNN架构**：卷积层+池化层+全连接层
4. **参数共享**：大大减少参数数量
5. **经典网络**：LeNet-5和AlexNet的贡献

### 关键优势

- **参数效率**：比全连接网络少几个数量级的参数
- **平移不变性**：能检测图像中任意位置的特征
- **层次特征**：从边缘到复杂模式的逐层抽象
- **空间结构**：保留图像的空间关系

### 思考题

1. 为什么CNN特别适合处理图像数据？
2. 卷积核的大小如何影响特征检测？
3. 池化层除了降维还有什么作用？

### 下节预告

下节课我们将学习注意力机制与Transformer，了解这个革命性的架构如何改变了NLP和计算机视觉领域。

**预习建议**：思考"注意力"在人类认知中的作用，以及如何让机器也具备"注意力"。

## 课后作业

### 基础作业
1. 手动计算一个3×3卷积核在5×5图像上的卷积结果
2. 比较最大池化和平均池化在不同场景下的效果
3. 分析LeNet-5和AlexNet的主要区别

### 进阶作业
1. 实现一个简单的CNN对MNIST数据集进行分类
2. 尝试不同的卷积核大小，观察对特征提取的影响
3. 设计一个CNN架构用于猫狗分类问题

### 思考题
1. 为什么现代CNN很少使用平均池化？
2. 如何选择合适的卷积核大小和数量？
3. CNN在哪些非图像任务中也能发挥作用？
