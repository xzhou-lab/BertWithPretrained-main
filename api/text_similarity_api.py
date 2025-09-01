import sys
import os
import logging
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import BertTokenizer

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import BertConfig
from model.DownstreamTasks.BertForTextSimilarity import BertForTextSimilarity
from utils import logger_init

# 初始化日志
logger_init(log_file_name='text_similarity_api', log_level=logging.INFO, log_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs'))

# 创建FastAPI应用
app = FastAPI(title="文本相似度计算API", description="使用BERT模型计算两个句子的相似度")

# 定义请求模型
class TextSimilarityRequest(BaseModel):
    sentence1: str
    sentence2: str

# 定义响应模型
class TextSimilarityResponse(BaseModel):
    similarity_score: float
    message: str

# 模型配置和加载
class ModelConfig:
    def __init__(self):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # 定义预训练模型目录
        self.pretrained_model_dir = os.path.join(self.project_dir, "bert_base_chinese")
        # 定义词汇表目录
        self.vocab_path = os.path.join(self.pretrained_model_dir, 'vocab.txt')
        # 定义训练所用设备
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        # 训练后的模型目录
        self.model_save_dir = os.path.join(self.project_dir, 'cache')
        self.max_sen_len = None
        self.num_labels = 1  # 相似度任务通常是回归问题
        
        # 导入原始bert中的配置参数
        bert_config_path = os.path.join(self.pretrained_model_dir, "config.json")
        bert_config = BertConfig.from_json_file(bert_config_path)
        for key, value in bert_config.__dict__.items():
            self.__dict__[key] = value

# 全局模型和分词器变量
model = None
tokenizer = None
config = None

# 加载模型和分词器
@app.on_event("startup")
def load_model():
    global model, tokenizer, config
    
    try:
        # 初始化配置
        config = ModelConfig()
        
        # 初始化分词器
        tokenizer = BertTokenizer.from_pretrained(config.pretrained_model_dir)
        
        # 初始化模型
        model = BertForTextSimilarity(config)
        
        # 加载预训练权重到BERT模型
        pretrained_model_path = os.path.join(config.pretrained_model_dir, 'pytorch_model.bin')
        if os.path.exists(pretrained_model_path):
            pretrained_state_dict = torch.load(pretrained_model_path)
            # 直接加载状态字典，忽略不匹配的键
            model.load_state_dict(pretrained_state_dict, strict=False)
            logging.info("## 成功加载BERT预训练权重（忽略不匹配的键）")
        else:
            logging.warning(f"## 未找到预训练权重文件: {pretrained_model_path}")
            
        # 加载微调后的模型权重
        model_save_path = os.path.join(config.model_save_dir, 'similarity_model.pt')
        if os.path.exists(model_save_path):
            loaded_paras = torch.load(model_save_path, map_location=config.device)
            model.load_state_dict(loaded_paras)
            logging.info("## 成功载入已有模型，准备进行预测......")
        else:
            logging.error(f"## 未找到训练好的模型文件: {model_save_path}")
            raise FileNotFoundError(f"训练好的模型文件不存在: {model_save_path}")
        
        # 移至设备并设置为评估模式
        model = model.to(config.device)
        model.eval()
        
        logging.info(f"模型成功加载并移至设备: {config.device}")
        logging.info("文本相似度计算API已准备就绪")
        
    except Exception as e:
        logging.error(f"加载模型时出错: {str(e)}")
        raise

# 文本预处理函数
def preprocess_text(text1: str, text2: str):
    """对输入文本进行预处理，转换为模型可接受的格式"""
    try:
        # 使用分词器处理文本
        # 注意：我们需要分别处理两个句子，然后按照模型期望的格式组织
        
        # 为每个句子添加[CLS]和[SEP]标记
        inputs1 = tokenizer(text1, return_tensors="pt", padding=True, truncation=True, max_length=config.max_sen_len)
        inputs2 = tokenizer(text2, return_tensors="pt", padding=True, truncation=True, max_length=config.max_sen_len)
        
        # 提取input_ids
        input_ids1 = inputs1['input_ids'].to(config.device)
        input_ids2 = inputs2['input_ids'].to(config.device)
        
        return input_ids1, input_ids2
        
    except Exception as e:
        logging.error(f"预处理文本时出错: {str(e)}")
        raise

# 计算文本相似度的API端点
@app.post("/compute_similarity", response_model=TextSimilarityResponse, summary="计算两个句子的相似度")
def compute_similarity(request: TextSimilarityRequest):
    """
    接收两个句子，返回它们的相似度分数
    - **sentence1**: 第一个句子
    - **sentence2**: 第二个句子
    - **返回**: 相似度分数（范围0-1，值越高表示越相似）
    """
    try:
        # 验证输入
        if not request.sentence1 or not request.sentence2:
            raise HTTPException(status_code=400, detail="输入句子不能为空")
        
        # 预处理文本
        input_ids1, input_ids2 = preprocess_text(request.sentence1, request.sentence2)
        
        # 使用模型进行预测
        with torch.no_grad():
            try:
                logits = model(
                    input_ids1=input_ids1,
                    input_ids2=input_ids2
                )
                
                # 检查输出是否有效
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    logging.error("模型输出包含NaN或无穷值")
                    # 替换NaN/无穷值为0
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=1.0, neginf=0.0)
                    
                # 提取相似度分数（sigmoid输出范围为0-1）
                similarity_score = logits.item()
                
            except Exception as e:
                logging.error(f"模型预测时出错: {str(e)}")
                raise HTTPException(status_code=500, detail=f"模型预测失败: {str(e)}")
        
        # 记录预测结果
        logging.info(f"计算相似度 - 句子1: '{request.sentence1}', 句子2: '{request.sentence2}', 相似度分数: {similarity_score:.4f}")
        
        # 返回结果
        return TextSimilarityResponse(
            similarity_score=round(similarity_score, 4),
            message="相似度计算成功"
        )
        
    except HTTPException as e:
        # 已处理的HTTP异常直接抛出
        raise
    except Exception as e:
        logging.error(f"处理请求时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=f"服务器内部错误: {str(e)}")

# 健康检查端点
@app.get("/health", summary="健康检查")
def health_check():
    """检查API和模型是否正常运行"""
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    return {"status": "healthy", "message": "API和模型运行正常"}

# 根端点
@app.get("/", summary="根端点")
def root():
    """API根端点，提供基本信息"""
    return {
        "api_name": "文本相似度计算API",
        "version": "1.0",
        "description": "使用BERT模型计算两个句子的相似度",
        "endpoints": [
            {"path": "/compute_similarity", "method": "POST", "description": "计算两个句子的相似度"},
            {"path": "/health", "method": "GET", "description": "健康检查"}
        ]
    }

# 如果直接运行此脚本，则启动服务器
if __name__ == "__main__":
    import uvicorn
    
    logging.info("启动文本相似度计算API服务器...")
    # 使用uvicorn运行FastAPI应用
    # 注意：生产环境中应使用gunicorn等WSGI服务器
    uvicorn.run(
        "text_similarity_api:app",
        host="0.0.0.0",  # 允许所有IP访问
        port=8000,       # 端口号
        reload=False,    # 开发环境可以设置为True，生产环境设置为False
        workers=1        # 工作进程数
    )