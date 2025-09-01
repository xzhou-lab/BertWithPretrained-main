# 文本相似度计算API

本API使用预训练的BERT模型封装为可调用的HTTP接口，用于计算两个句子之间的相似度。

## 功能特点

- 使用BERT模型计算中文文本相似度
- 提供简单的RESTful API接口
- 支持健康检查和基本信息查询
- 完善的错误处理和日志记录

## 环境要求

- Python 3.7+ 
- 详见[requirements.txt](requirements.txt)

## 快速开始

### 1. 安装依赖

```bash
cd d:\4_Study\BertWithPretrained-main\api
pip install -r requirements.txt
```

### 2. 启动API服务

```bash
python text_similarity_api.py
```

或者使用uvicorn直接启动（推荐生产环境）：

```bash
uvicorn text_similarity_api:app --host 0.0.0.0 --port 8000 --workers 4
```

### 3. 访问API文档

启动服务后，可以访问以下URL查看自动生成的API文档：

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)

## API端点

### 根端点

```
GET /
```

返回API的基本信息，包括名称、版本、描述和可用端点列表。

### 健康检查

```
GET /health
```

检查API和模型是否正常运行。返回状态码200表示正常，503表示模型未加载。

### 计算文本相似度

```
POST /compute_similarity
```

**请求体（JSON格式）：**

```json
{
  "sentence1": "第一个句子",
  "sentence2": "第二个句子"
}
```

**响应体（JSON格式）：**

```json
{
  "similarity_score": 0.8562,
  "message": "相似度计算成功"
}
```

其中`similarity_score`是0-1之间的浮点数，表示两个句子的相似度，值越高表示越相似。

## 使用示例

### Python请求示例

```python
import requests
import json

# API端点
url = "http://localhost:8000/compute_similarity"

# 请求数据
payload = {
    "sentence1": "我喜欢吃苹果",
    "sentence2": "我爱吃苹果"
}

# 发送POST请求
headers = {'Content-Type': 'application/json'}
response = requests.post(url, data=json.dumps(payload), headers=headers)

# 处理响应
if response.status_code == 200:
    result = response.json()
    print(f"相似度分数: {result['similarity_score']}")
else:
    print(f"请求失败: {response.status_code}, {response.text}")
```

### cURL请求示例

```bash
curl -X POST "http://localhost:8000/compute_similarity" \
  -H "Content-Type: application/json" \
  -d '{"sentence1": "我喜欢吃苹果", "sentence2": "我爱吃苹果"}'
```

## 注意事项

1. 确保模型文件`similarity_model.pt`存在于`d:\4_Study\BertWithPretrained-main\cache`目录中
2. 确保预训练BERT模型文件存在于`d:\4_Study\BertWithPretrained-main\bert_base_chinese`目录中
3. API默认监听8000端口，可根据需要修改
4. 生产环境建议使用反向代理（如Nginx）和WSGI服务器（如Gunicorn+Uvicorn）部署
5. 日志文件保存在`d:\4_Study\BertWithPretrained-main\logs`目录下

## 故障排除

- 如果API启动失败，检查模型文件和预训练权重是否存在
- 如果预测结果异常，检查输入文本格式是否正确
- 查看日志文件了解详细错误信息