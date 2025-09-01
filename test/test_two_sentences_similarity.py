#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#bert模型方法测试
import sys
import os
import torch
import logging

# 添加项目根目录到Python路径
sys.path.append("../")
from utils import logger_init
from model import BertConfig
from model.DownstreamTasks.BertForTextSimilarity import BertForTextSimilarity
from transformers import BertTokenizer


class ModelConfig:
    def __init__(self):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # 定义预训练模型目录
        self.pretrained_model_dir = os.path.join(self.project_dir, "bert_base_chinese")
        # 定义训练后的模型目录
        self.model_save_dir = os.path.join(self.project_dir, 'cache')
        self.model_save_path = os.path.join(self.model_save_dir, 'similarity_model.pt')
        self.max_position_embeddings = 512
        # 日志
        self.logs_save_dir = os.path.join(self.project_dir, 'logs')
        logger_init(log_file_name='two_sentences_similarity_test', log_level=logging.INFO,
                    log_dir=self.logs_save_dir)

        # 导入原始bert中的配置参数
        bert_config_path = os.path.join(self.pretrained_model_dir, "config.json")
        bert_config = BertConfig.from_json_file(bert_config_path)
        for key, value in bert_config.__dict__.items():
            self.__dict__[key] = value


def test_two_sentences_similarity(config, sentence1, sentence2):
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

    # 加载训练好的模型权重
    if os.path.exists(config.model_save_path):
        loaded_paras = torch.load(config.model_save_path)
        model.load_state_dict(loaded_paras)
        logging.info("## 成功载入训练好的模型权重")
    else:
        logging.warning(f"## 未找到训练好的模型权重文件: {config.model_save_path}")

    # 初始化分词器 tokenizer
    # bert_base_chinese 中要有 config.json 和 vocab.txt
    tokenizer = BertTokenizer.from_pretrained(config.pretrained_model_dir , local_files_only = True)
    sep_token_id = tokenizer.sep_token_id

    # 测试模型
    model.eval()
    with torch.no_grad():
        logging.info("## 开始测试文本相似度")

        # 对输入句子进行编码
        # 使用模型配置中的最大长度
        max_length = config.max_position_embeddings
        encoded_input = tokenizer(
            [sentence1, sentence2],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=max_length)
        input_ids = encoded_input['input_ids']

        # 分割句子对
        # 找到第一个[SEP]标记的位置
        sep_mask = (input_ids[0] == sep_token_id)
        sep_indices = sep_mask.nonzero()
        if sep_indices.numel() == 0:
            logging.error("## 未找到[SEP]标记，无法分割句子")
            return

        sep_pos = sep_indices[0][0].item()
        input_ids1 = input_ids[0][:sep_pos + 1].unsqueeze(1)  # [seq_len, 1]
        input_ids2 = input_ids[1].unsqueeze(1)  # [seq_len, 1]

        # 预测相似度
        try:
            similarity = model(input_ids1, input_ids2)
            logging.info(f"\n## 句子1: {sentence1}")
            logging.info(f"## 句子2: {sentence2}")
            logging.info(f"## 预测相似度: {similarity.item():.4f}")
            return similarity.item()
        except Exception as e:
            logging.error(f"## 预测相似度时出错: {str(e)}")
            return None


if __name__ == '__main__':
    config = ModelConfig()
    # 测试用例中的两个句子
    sentence1 = "贷款额度"
    sentence2 = "单笔限额"
    logging.info("## 测试用例: 计算两个句子的相似度")
    similarity = test_two_sentences_similarity(config, sentence1, sentence2)
    print(f"相似度: {similarity:.4f}")
