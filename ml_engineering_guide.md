# ML工程师（后端视角）核心技能清单

## 你需要掌握的技能

### 1. 模型部署与服务化

#### TensorFlow Serving
```bash
# 启动模型服务
docker run -d --name tf_serving \
  -p 8500:8500 \
  -p 8501:8501 \
  --mount type=bind,source=/models,target=/models \
  -e MODEL_NAME=my_model \
  tensorflow/serving
```

#### 关键配置
- **批处理配置**：提升吞吐量
- **版本管理**：A/B测试、灰度发布
- **模型热更新**：零停机部署
- **负载均衡**：多实例扩展

#### REST vs gRPC
```python
# REST API（简单，适合低QPS）
POST http://localhost:8501/v1/models/my_model:predict

# gRPC（高性能，适合高QPS）
# 使用 tensorflow-serving-api
from tensorflow_serving.apis import predict_pb2
```

---

### 2. 性能优化（后端工程师的强项）

#### 批处理（Batching）
```python
# 配置文件: batching_config.txt
max_batch_size { value: 32 }
batch_timeout_micros { value: 1000 }
max_enqueued_batches { value: 100 }
num_batch_threads { value: 4 }
```

#### 模型优化
- **量化**：FP32 → INT8（减少4倍大小）
- **剪枝**：去除冗余参数
- **蒸馏**：用小模型模拟大模型
- **TensorRT**：NVIDIA GPU加速（2-5倍）

```python
# 转换为TensorFlow Lite（移动端）
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
```

#### 缓存策略
```python
# Redis缓存预测结果
import redis
import hashlib

def cached_predict(input_data):
    cache_key = hashlib.md5(str(input_data).encode()).hexdigest()
    cached = redis_client.get(cache_key)
    
    if cached:
        return json.loads(cached)
    
    result = model.predict(input_data)
    redis_client.setex(cache_key, 3600, json.dumps(result))
    return result
```

---

### 3. 监控与可观测性

#### 关键指标
```python
# Prometheus metrics
from prometheus_client import Counter, Histogram

prediction_counter = Counter('model_predictions_total', 'Total predictions')
prediction_latency = Histogram('model_prediction_latency_seconds', 'Prediction latency')

@prediction_latency.time()
def predict(data):
    prediction_counter.inc()
    return model.predict(data)
```

#### 监控项目
- **请求量**：QPS、峰值
- **延迟**：P50、P95、P99
- **错误率**：4xx、5xx
- **资源使用**：CPU、内存、GPU利用率
- **模型漂移**：输入分布变化检测

#### 告警规则
```yaml
# Prometheus alert rules
groups:
- name: ml_service
  rules:
  - alert: HighPredictionLatency
    expr: prediction_latency_seconds{quantile="0.99"} > 1.0
    for: 5m
    
  - alert: ModelErrorRate
    expr: rate(prediction_errors_total[5m]) > 0.05
```

---

### 4. 微服务架构集成

#### API Gateway设计
```python
# FastAPI示例
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import tensorflow as tf

app = FastAPI()
model = tf.keras.models.load_model('./model')

class PredictionRequest(BaseModel):
    features: list[float]

class PredictionResponse(BaseModel):
    prediction: float
    confidence: float

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        input_data = np.array([request.features])
        prediction = model.predict(input_data)
        
        return PredictionResponse(
            prediction=float(prediction[0][0]),
            confidence=float(np.max(prediction))
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}
```

#### 异步处理
```python
# Celery异步任务队列
from celery import Celery

celery_app = Celery('ml_tasks', broker='redis://localhost:6379')

@celery_app.task
def async_batch_prediction(batch_data):
    results = []
    for data in batch_data:
        result = model.predict(data)
        results.append(result)
    return results

# 调用
task = async_batch_prediction.delay(large_batch)
result = task.get(timeout=30)
```

---

### 5. CI/CD与自动化

#### 模型版本管理
```bash
# 目录结构
/models/
  └── image_classifier/
      ├── 1/  # 旧版本
      ├── 2/  # 当前版本
      └── 3/  # 金丝雀版本
```

#### 自动化测试
```python
# 模型推理测试
import pytest

def test_model_inference():
    input_data = np.random.random((1, 224, 224, 3))
    output = model.predict(input_data)
    
    assert output.shape == (1, 1000)
    assert np.sum(output) - 1.0 < 0.01  # softmax总和应为1

def test_model_latency():
    start = time.time()
    model.predict(test_input)
    latency = time.time() - start
    
    assert latency < 0.1  # SLA: 100ms
```

#### 部署流水线
```yaml
# .github/workflows/deploy-model.yml
name: Deploy ML Model

on:
  push:
    paths:
      - 'models/**'

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - name: Validate model
        run: python scripts/validate_model.py
        
      - name: Performance test
        run: python scripts/benchmark.py
        
      - name: Deploy to staging
        run: kubectl apply -f k8s/staging/
        
      - name: Smoke test
        run: python scripts/smoke_test.py
        
      - name: Deploy to production
        run: kubectl apply -f k8s/production/
```

---

### 6. Kubernetes部署

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: tf-serving
spec:
  replicas: 3
  selector:
    matchLabels:
      app: tf-serving
  template:
    metadata:
      labels:
        app: tf-serving
    spec:
      containers:
      - name: tf-serving
        image: tensorflow/serving:latest
        ports:
        - containerPort: 8501
        env:
        - name: MODEL_NAME
          value: "my_model"
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        livenessProbe:
          httpGet:
            path: /v1/models/my_model
            port: 8501
          initialDelaySeconds: 30
        readinessProbe:
          httpGet:
            path: /v1/models/my_model
            port: 8501
          initialDelaySeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: tf-serving-service
spec:
  selector:
    app: tf-serving
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8501
  type: LoadBalancer
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: tf-serving-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: tf-serving
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

---

### 7. 成本优化

#### GPU资源管理
```yaml
# GPU节点池配置
nodeSelector:
  cloud.google.com/gke-accelerator: nvidia-tesla-t4

resources:
  limits:
    nvidia.com/gpu: 1
```

#### Spot实例使用
```python
# 处理抢占式实例中断
import signal
import sys

def graceful_shutdown(signum, frame):
    print("Received termination signal, draining requests...")
    # 停止接受新请求
    app.state.accepting_requests = False
    # 等待现有请求完成
    time.sleep(30)
    sys.exit(0)

signal.signal(signal.SIGTERM, graceful_shutdown)
```

#### 模型共享与复用
```python
# 多模型服务（降低资源占用）
model_config = """
model_config_list {
  config {
    name: 'model_a'
    base_path: '/models/model_a'
  }
  config {
    name: 'model_b'
    base_path: '/models/model_b'
  }
}
"""
```

---

## 实战项目建议

### 项目1：图像分类API服务（1周）
- 使用预训练MobileNet
- FastAPI封装REST接口
- Docker容器化
- 实现健康检查和指标暴露

### 项目2：高性能推理服务（2周）
- TensorFlow Serving部署
- 批处理优化
- gRPC接口
- Kubernetes部署
- Prometheus监控

### 项目3：模型A/B测试平台（2周）
- 多版本模型部署
- 流量分割
- 效果对比分析
- 自动化回滚

---

## 学习资源（工程导向）

### 文档
- **TensorFlow Serving官方文档**: https://www.tensorflow.org/tfx/guide/serving
- **MLOps指南**: https://ml-ops.org/
- **Google MLOps最佳实践**: https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning

### 书籍
- *Designing Machine Learning Systems* - Chip Huyen
- *Building Machine Learning Powered Applications* - Emmanuel Ameisen
- *ML Engineering* - Andriy Burkov

### 工具链
- **模型服务**: TensorFlow Serving, TorchServe, Triton Inference Server
- **容器编排**: Kubernetes, Docker Swarm
- **监控**: Prometheus, Grafana, ELK Stack
- **特征存储**: Feast, Tecton
- **实验跟踪**: MLflow, Weights & Biases

---

## 和算法工程师的分工

| 职责 | 算法工程师 | ML工程师（你） |
|-----|-----------|---------------|
| 模型设计 | ✅ | ❌ |
| 调参训练 | ✅ | ❌ |
| 模型部署 | ❌ | ✅ |
| 性能优化 | ⚠️ (算法层面) | ✅ (系统层面) |
| 监控告警 | ❌ | ✅ |
| 扩展性 | ❌ | ✅ |
| 成本控制 | ❌ | ✅ |
| 与业务系统集成 | ❌ | ✅ |

---

## 快速上手清单（第一周）

- [ ] 安装TensorFlow和Docker
- [ ] 运行一个预训练模型
- [ ] 用TensorFlow Serving部署模型
- [ ] 用curl/Postman调用模型API
- [ ] 编写Python客户端调用模型
- [ ] 添加Prometheus指标
- [ ] Docker Compose本地部署完整栈
- [ ] 压测工具测试QPS和延迟

**记住：你不需要理解模型内部原理，只需要让它稳定、快速、可靠地运行！**
