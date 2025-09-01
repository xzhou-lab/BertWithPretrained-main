import sys
import logging
import json

# BertConfig 在 model/BasicBert/BertConfig.py 中
from model.BasicBert.BertConfig import BertConfig
from Tasks.TaskForSingleSentenceClassification import ModelConfig, train, inference

sys.path.append('Tasks')

if __name__ == '__main__':
    # 从本地文件加载配置
    json_file = 'bert_base_chinese/config.json'
    bert_config = BertConfig.from_json_file(json_file)
    
    # 初始化任务配置
    model_config = ModelConfig()
    
    # 将 bert 配置参数合并到任务配置中
    for key, value in bert_config.__dict__.items():
        model_config.__dict__[key] = value
    
    train(model_config)
    inference(model_config)