#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#模板匹配方法测试
import sys
import os
import logging

# 添加项目根目录到Python路径
sys.path.append("../")
from Tasks.TaskMatchForTextSimilarity import ModelConfig, TemplateMatchModel

# 初始化日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 加载配置
config = ModelConfig()

# 初始化并加载模型
model = TemplateMatchModel(config)
model_save_path = os.path.join(config.model_save_dir, 'template_match_model.pkl')

if os.path.exists(model_save_path):
    model.load(model_save_path)
    logging.info(f"成功加载模型: {model_save_path}")
else:
    logging.error(f"未找到模型文件: {model_save_path}")
    sys.exit(1)

# 测试相同句子的相似度
logging.info("\n测试相同句子的相似度:")
sentence = "这是一个测试句子"
similarity = model.predict_similarity(sentence, sentence)
logging.info(f"句子1: {sentence}")
logging.info(f"句子2: {sentence}")
logging.info(f"预测相似度: {similarity:.3f}")

# 测试相似句子的相似度
logging.info("\n测试相似句子的相似度:")
sentence1 = "这是一个测试句子"
sentence2 = "这是另一个类似的测试句子"
similarity = model.predict_similarity(sentence1, sentence2)
logging.info(f"句子1: {sentence1}")
logging.info(f"句子2: {sentence2}")
logging.info(f"预测相似度: {similarity:.3f}")

# 打印TF-IDF向量器的参数
logging.info("\nTF-IDF向量器参数:")
logging.info(f"min_df: {model.vectorizer.min_df}")
logging.info(f"max_df: {model.vectorizer.max_df}")
logging.info(f"ngram_range: {model.vectorizer.ngram_range}")
logging.info(f"use_idf: {model.vectorizer.use_idf}")

# 查看词汇表大小
logging.info(f"词汇表大小: {len(model.vectorizer.vocabulary_)}")

# 测试分词函数
logging.info("\n测试分词函数:")
tokens = model.tokenize(sentence)
logging.info(f"句子: {sentence}")
logging.info(f"分词结果: {tokens}")

# 查看向量表示
logging.info("\n查看向量表示:")
vector = model.vectorizer.transform([sentence])
logging.info(f"向量维度: {vector.shape}")
logging.info(f"非零元素数量: {vector.nnz}")