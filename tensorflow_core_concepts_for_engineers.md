# TensorFlow核心概念（ML工程师必备）

## 目标：理解"模型黑盒"的输入输出，而不是设计模型

---

## 1. Tensor（张量）- 数据的容器

### 什么是Tensor？
**简单理解：多维数组 + 元数据（形状、类型、设备）**

```python
import tensorflow as tf
import numpy as np

# 创建张量
t1 = tf.constant([1, 2, 3])                    # 1维张量（向量）
t2 = tf.constant([[1, 2], [3, 4]])             # 2维张量（矩阵）
t3 = tf.constant([[[1, 2], [3, 4]]])           # 3维张量

# 关键属性（工程师必须理解）
print(f"形状: {t2.shape}")      # (2, 2) - 2行2列
print(f"数据类型: {t2.dtype}")  # int32
print(f"设备位置: {t2.device}") # CPU:0 或 GPU:0
print(f"维度数: {t2.ndim}")     # 2
```

### 工程场景中的Tensor

```python
# 场景1：图像数据
image = tf.constant(np.random.random((224, 224, 3)), dtype=tf.float32)
# shape: (height, width, channels) - 224x224的RGB图像

# 场景2：批量图像
batch_images = tf.constant(np.random.random((32, 224, 224, 3)), dtype=tf.float32)
# shape: (batch_size, height, width, channels) - 32张图像

# 场景3：文本序列
text_ids = tf.constant([[101, 2023, 2003], [101, 7592, 102]])
# shape: (batch_size, sequence_length) - 2个句子，每个最多3个token

# 场景4：时间序列
timeseries = tf.constant(np.random.random((100, 10)), dtype=tf.float32)
# shape: (time_steps, features) - 100个时间点，每个10个特征
```

### 与NumPy的转换（工程中常用）

```python
# Tensor → NumPy（用于可视化、保存文件）
tensor = tf.constant([[1, 2], [3, 4]])
numpy_array = tensor.numpy()
print(type(numpy_array))  # <class 'numpy.ndarray'>

# NumPy → Tensor（用于模型推理）
array = np.array([[1, 2], [3, 4]])
tensor = tf.constant(array)

# 工程实战：从图像文件到Tensor
from PIL import Image
img = Image.open('photo.jpg')
img_array = np.array(img) / 255.0  # 归一化到[0,1]
img_tensor = tf.constant(img_array, dtype=tf.float32)
```

---

## 2. 模型的输入输出格式（关键！）

### 查看模型签名（工程师第一件事）

```python
# 加载SavedModel
import tensorflow as tf

model = tf.saved_model.load('/path/to/saved_model')

# 查看模型接受什么输入、返回什么输出
print(model.signatures)
# 输出示例：
# {
#   'serving_default': <ConcreteFunction signature(
#       input_1: TensorSpec(shape=(None, 224, 224, 3), dtype=tf.float32)
#     ) -> {
#       'predictions': TensorSpec(shape=(None, 1000), dtype=tf.float32)
#     }>
# }
```

**解读**：
- `input_1`: 输入名称
- `shape=(None, 224, 224, 3)`: 
  - `None`: 批量大小可变
  - `224, 224`: 图像尺寸
  - `3`: RGB三通道
- `dtype=tf.float32`: 数据类型必须是32位浮点数
- `predictions`: 输出名称
- `shape=(None, 1000)`: 1000个类别的概率

### 实际调用

```python
# 准备符合签名要求的输入
input_data = tf.random.normal((1, 224, 224, 3))  # 批量大小=1

# 推理
infer = model.signatures['serving_default']
output = infer(input_1=input_data)

# 输出是字典
predictions = output['predictions']
print(predictions.shape)  # (1, 1000)

# 获取Top-5预测
top5_indices = tf.nn.top_k(predictions, k=5).indices
print(top5_indices.numpy())  # [123, 456, 789, 12, 345]
```

---

## 3. 常见数据类型（dtype）

```python
# 整数类型
tf.int8     # -128 到 127（节省内存）
tf.int32    # 标准整数（默认）
tf.int64    # 大整数

# 浮点类型
tf.float16  # 半精度（GPU加速，精度稍低）
tf.float32  # 单精度（默认，最常用）
tf.float64  # 双精度（科学计算）

# 布尔类型
tf.bool     # True/False

# 字符串类型
tf.string   # 文本数据（如文件路径）

# 工程实战：类型转换
tensor_int = tf.constant([1, 2, 3], dtype=tf.int32)
tensor_float = tf.cast(tensor_int, tf.float32)  # 转换为浮点数

# 常见问题：类型不匹配导致错误
# 错误示例
x = tf.constant([1, 2, 3], dtype=tf.int32)
y = tf.constant([1.0, 2.0, 3.0], dtype=tf.float32)
# z = x + y  # 报错：类型不匹配

# 正确做法
z = tf.cast(x, tf.float32) + y  # 先转换类型
```

---

## 4. 变量（Variable）vs 常量（Constant）

### 工程师视角的区别

```python
# Constant（常量）- 不可修改
const = tf.constant([1, 2, 3])
# const[0] = 10  # 报错！常量不可修改

# Variable（变量）- 可修改（模型权重就是变量）
var = tf.Variable([1, 2, 3])
var.assign([4, 5, 6])  # 修改成功
print(var.numpy())  # [4, 5, 6]

# 工程场景：模型权重
model = tf.keras.applications.MobileNet()
for var in model.trainable_variables:
    print(f"{var.name}: {var.shape}")
# 输出：
# conv1/kernel:0: (3, 3, 3, 32)  ← 卷积核权重
# conv1/bias:0: (32,)            ← 偏置项
```

**工程意义**：
- 推理时：只读取Variable，不修改
- 优化模型时：可能需要量化Variable（FP32→INT8）
- 保存模型时：Variable被序列化到文件

---

## 5. 操作（Operations）- 数据流动

### 常见操作

```python
# 数学运算
a = tf.constant([1, 2, 3])
b = tf.constant([4, 5, 6])
c = a + b          # 逐元素相加
d = a * b          # 逐元素相乘
e = tf.matmul(a, b)  # 矩阵乘法（需要形状匹配）

# 形状操作（工程中超级常用！）
x = tf.constant([[1, 2], [3, 4]])

# reshape - 改变形状
y = tf.reshape(x, [4, 1])  # (2,2) → (4,1)

# expand_dims - 增加维度
z = tf.expand_dims(x, axis=0)  # (2,2) → (1,2,2)

# squeeze - 移除维度
w = tf.squeeze(z)  # (1,2,2) → (2,2)

# 工程实战：批处理
single_image = tf.constant(np.random.random((224, 224, 3)))
# 添加batch维度
batch = tf.expand_dims(single_image, axis=0)  # (224,224,3) → (1,224,224,3)

# 推理后移除batch维度
prediction = model(batch)  # (1, 1000)
single_prediction = tf.squeeze(prediction)  # (1000,)
```

### 实际场景：数据预处理

```python
def preprocess_image(image_path):
    """工程中的典型预处理流程"""
    # 1. 读取图像
    image_string = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image_string, channels=3)
    
    # 2. 调整大小
    image = tf.image.resize(image, [224, 224])
    
    # 3. 归一化（重要！模型训练时的预处理）
    image = image / 255.0
    
    # 4. 添加batch维度
    image = tf.expand_dims(image, axis=0)
    
    return image

# 使用
input_tensor = preprocess_image('photo.jpg')
output = model(input_tensor)
```

---

## 6. Dataset API（高性能数据管道）

### 为什么工程师需要理解这个？
在生产环境处理大量数据时，性能至关重要！

```python
import tensorflow as tf

# 场景1：从内存数据创建
data = tf.data.Dataset.from_tensor_slices([1, 2, 3, 4, 5])

# 场景2：从文件列表创建
image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']
dataset = tf.data.Dataset.from_tensor_slices(image_paths)

# 常用操作
dataset = (dataset
    .map(preprocess_image)       # 预处理
    .batch(32)                   # 批处理
    .prefetch(tf.data.AUTOTUNE)  # 预取数据（提升性能）
)

# 遍历数据
for batch in dataset:
    predictions = model(batch)
    # 处理预测结果...
```

### 性能优化技巧

```python
# 不好的做法（串行处理）
dataset = tf.data.Dataset.from_tensor_slices(file_paths)
dataset = dataset.map(preprocess_image)  # 慢！

# 好的做法（并行处理）
dataset = tf.data.Dataset.from_tensor_slices(file_paths)
dataset = dataset.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE  # 自动调整并行数
)
dataset = dataset.prefetch(tf.data.AUTOTUNE)  # 预取下一批数据

# 工程实战：批量推理
def batch_inference(image_paths, batch_size=32):
    dataset = (tf.data.Dataset.from_tensor_slices(image_paths)
        .map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    
    results = []
    for batch in dataset:
        predictions = model(batch)
        results.append(predictions.numpy())
    
    return np.concatenate(results, axis=0)

# 使用
predictions = batch_inference(['img1.jpg', 'img2.jpg', ...])
```

---

## 7. 模型对象（Keras Model）

### 理解模型结构

```python
import tensorflow as tf

# 方式1：加载预训练模型
model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    weights='imagenet'
)

# 查看模型架构（工程师必备）
model.summary()
# 输出：
# Layer (type)                Output Shape              Param #
# =================================================================
# input_1 (InputLayer)        [(None, 224, 224, 3)]     0
# Conv1 (Conv2D)              (None, 112, 112, 32)      864
# ...

# 查看输入输出
print(f"输入形状: {model.input_shape}")   # (None, 224, 224, 3)
print(f"输出形状: {model.output_shape}")  # (None, 1000)

# 获取中间层输出（调试用）
layer_name = 'Conv1'
intermediate_model = tf.keras.Model(
    inputs=model.input,
    outputs=model.get_layer(layer_name).output
)
```

### 模型推理

```python
# 单样本推理
input_data = tf.random.normal((1, 224, 224, 3))
output = model(input_data)  # 或 model.predict(input_data)
print(output.shape)  # (1, 1000)

# 批量推理
batch_data = tf.random.normal((32, 224, 224, 3))
batch_output = model.predict(batch_data, batch_size=32)
print(batch_output.shape)  # (32, 1000)

# 工程实战：带后处理
def predict_with_postprocess(image):
    # 预处理
    input_tensor = preprocess_image(image)
    
    # 推理
    predictions = model(input_tensor)
    
    # 后处理
    top5 = tf.nn.top_k(predictions, k=5)
    top5_classes = top5.indices[0].numpy()
    top5_probs = top5.values[0].numpy()
    
    return {
        'classes': top5_classes.tolist(),
        'probabilities': top5_probs.tolist()
    }
```

---

## 8. 保存与加载（SavedModel格式）

### 理解SavedModel目录结构

```bash
saved_model/
├── assets/              # 资源文件（如词表）
├── variables/           # 模型权重
│   ├── variables.data-00000-of-00001
│   └── variables.index
└── saved_model.pb       # 计算图定义
```

### 保存模型

```python
# 保存Keras模型
model = tf.keras.applications.MobileNetV2()
model.save('/tmp/my_model')

# 或使用SavedModel格式（推荐）
tf.saved_model.save(model, '/tmp/my_saved_model')
```

### 加载模型（生产环境）

```python
# 方式1：Keras加载（简单）
model = tf.keras.models.load_model('/tmp/my_model')

# 方式2：SavedModel加载（推荐，更灵活）
loaded = tf.saved_model.load('/tmp/my_saved_model')
infer = loaded.signatures['serving_default']

# 调用
output = infer(input_1=input_tensor)
```

### 检查模型签名（工程师必会）

```bash
# 使用命令行工具
saved_model_cli show --dir /tmp/my_saved_model --all

# 输出：
# signature_def['serving_default']:
#   inputs['input_1'] tensor_info:
#       dtype: DT_FLOAT
#       shape: (-1, 224, 224, 3)
#   outputs['predictions'] tensor_info:
#       dtype: DT_FLOAT
#       shape: (-1, 1000)
```

---

## 9. 设备管理（CPU/GPU）

### 查看可用设备

```python
import tensorflow as tf

# 列出所有设备
print(tf.config.list_physical_devices())
# [PhysicalDevice(name='/physical_device:CPU:0', device_type='CPU'),
#  PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]

# 只看GPU
gpus = tf.config.list_physical_devices('GPU')
print(f"可用GPU数量: {len(gpus)}")
```

### 手动指定设备（工程中有时需要）

```python
# 强制在CPU上运行
with tf.device('/CPU:0'):
    output = model(input_data)

# 强制在GPU上运行
with tf.device('/GPU:0'):
    output = model(input_data)

# 工程实战：GPU内存增长控制
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    # 设置按需分配GPU内存（避免占满）
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    
    # 或限制GPU内存使用
    tf.config.set_logical_device_configuration(
        gpus[0],
        [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]  # 4GB
    )
```

---

## 10. 常见错误与调试

### 错误1：形状不匹配

```python
# 错误示例
model = tf.keras.applications.MobileNetV2()  # 期望 (None, 224, 224, 3)
wrong_input = tf.random.normal((128, 128, 3))  # 错误形状
# model(wrong_input)  # 报错！

# 解决方法：调整输入形状
correct_input = tf.image.resize(wrong_input, [224, 224])
correct_input = tf.expand_dims(correct_input, axis=0)  # 添加batch维度
output = model(correct_input)  # 成功
```

### 错误2：数据类型不匹配

```python
# 错误示例
input_uint8 = tf.constant(np.random.randint(0, 255, (1, 224, 224, 3)), dtype=tf.uint8)
# model(input_uint8)  # 报错！模型期望float32

# 解决方法：转换类型并归一化
input_float = tf.cast(input_uint8, tf.float32) / 255.0
output = model(input_float)  # 成功
```

### 错误3：批量维度缺失

```python
# 错误示例
single_image = tf.random.normal((224, 224, 3))  # 缺少batch维度
# model(single_image)  # 报错！

# 解决方法
batched_image = tf.expand_dims(single_image, axis=0)  # (224,224,3) → (1,224,224,3)
output = model(batched_image)
```

### 调试技巧

```python
# 打印张量形状
@tf.function
def debug_model(input_data):
    x = model.layers[0](input_data)
    tf.print("Layer 0 output shape:", tf.shape(x))
    x = model.layers[1](x)
    tf.print("Layer 1 output shape:", tf.shape(x))
    return x

# 启用eager execution（调试模式）
tf.config.run_functions_eagerly(True)  # 立即执行，不构建图
output = model(input_data)
tf.config.run_functions_eagerly(False)  # 恢复图模式（性能更好）
```

---

## 11. 实战：完整推理流程

```python
import tensorflow as tf
import numpy as np
from PIL import Image

class ImageClassifier:
    """工程化的图像分类服务"""
    
    def __init__(self, model_path):
        # 加载模型
        self.model = tf.saved_model.load(model_path)
        self.infer = self.model.signatures['serving_default']
        
        # 获取输入输出名称（从签名中）
        self.input_name = list(self.infer.structured_input_signature[1].keys())[0]
        self.output_name = list(self.infer.structured_outputs.keys())[0]
        
        # 获取输入形状
        input_spec = self.infer.structured_input_signature[1][self.input_name]
        self.input_shape = input_spec.shape[1:]  # 去掉batch维度
        print(f"模型输入形状: {self.input_shape}")
    
    def preprocess(self, image_path):
        """预处理"""
        # 读取图像
        image = Image.open(image_path).convert('RGB')
        
        # 调整大小
        image = image.resize(self.input_shape[:2])
        
        # 转换为Tensor
        image_array = np.array(image, dtype=np.float32)
        image_array /= 255.0  # 归一化
        
        # 添加batch维度
        image_tensor = tf.expand_dims(image_array, axis=0)
        
        return image_tensor
    
    def predict(self, image_path):
        """推理"""
        # 预处理
        input_tensor = self.preprocess(image_path)
        
        # 推理
        output = self.infer(**{self.input_name: input_tensor})
        predictions = output[self.output_name]
        
        # 后处理
        top5 = tf.nn.top_k(predictions, k=5)
        
        return {
            'top5_classes': top5.indices[0].numpy().tolist(),
            'top5_scores': top5.values[0].numpy().tolist()
        }
    
    def batch_predict(self, image_paths, batch_size=32):
        """批量推理（高性能）"""
        dataset = (tf.data.Dataset.from_tensor_slices(image_paths)
            .map(self.preprocess, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )
        
        results = []
        for batch in dataset:
            output = self.infer(**{self.input_name: batch})
            predictions = output[self.output_name]
            results.append(predictions.numpy())
        
        return np.concatenate(results, axis=0)

# 使用
classifier = ImageClassifier('/path/to/saved_model')
result = classifier.predict('photo.jpg')
print(result)
```

---

## 12. 学习路径建议

### 第1天：基础概念
```python
# 练习：创建、转换、操作Tensor
import tensorflow as tf

# TODO: 创建不同形状的Tensor
# TODO: NumPy转换
# TODO: 形状操作（reshape, expand_dims, squeeze）
# TODO: 数学运算
```

### 第2天：模型加载与推理
```python
# 练习：使用预训练模型
model = tf.keras.applications.MobileNetV2()
# TODO: 查看模型结构
# TODO: 准备输入数据
# TODO: 执行推理
# TODO: 解析输出
```

### 第3天：SavedModel格式
```bash
# TODO: 使用saved_model_cli检查模型
# TODO: 理解signatures
# TODO: 加载并调用SavedModel
```

### 第4天：数据预处理
```python
# TODO: 图像预处理流程
# TODO: 文本预处理流程
# TODO: 数据归一化
```

### 第5天：Dataset API
```python
# TODO: 创建Dataset
# TODO: map操作
# TODO: batch + prefetch性能优化
```

### 第6-7天：实战项目
- 构建完整的推理服务
- 集成TensorFlow Serving
- 添加监控指标

---

## 总结：工程师需要掌握的核心

| 概念 | 重要性 | 应用场景 |
|-----|--------|---------|
| Tensor形状操作 | ⭐⭐⭐⭐⭐ | 数据预处理、调试 |
| 模型签名 | ⭐⭐⭐⭐⭐ | 理解输入输出格式 |
| SavedModel | ⭐⭐⭐⭐⭐ | 模型部署 |
| Dataset API | ⭐⭐⭐⭐ | 批量推理、性能优化 |
| 设备管理 | ⭐⭐⭐⭐ | GPU资源控制 |
| 类型转换 | ⭐⭐⭐⭐ | 调试常见问题 |
| 变量vs常量 | ⭐⭐⭐ | 理解模型结构 |
| 中间层输出 | ⭐⭐⭐ | 特征提取、调试 |

**记住：你不需要理解反向传播、梯度下降，但必须理解数据如何流经模型！**
