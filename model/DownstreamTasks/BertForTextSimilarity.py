import torch
import torch.nn as nn
import logging
from model.BasicBert.Bert import BertModel
from model.BasicBert.BertConfig import BertConfig

class BertForTextSimilarity(nn.Module):
    def __init__(self, config: BertConfig):
        super(BertForTextSimilarity, self).__init__()
        self.bert = BertModel(config)
        # 增加 dropout 率以增强正则化
        self.dropout = nn.Dropout(config.hidden_dropout_prob + 0.1)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size)
        # 输入维度为3*hidden_size（拼接后）
        self.classifier = nn.Linear(config.hidden_size * 3, 1)
        self.sigmoid = nn.Sigmoid()
        # 初始化分类器权重
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        # 添加权重衰减到分类器层
        self.classifier.weight_decay = 0.01


    def forward(self, input_ids1: dict , input_ids2: dict) -> torch.Tensor:
        # 处理第一个句子：获取BERT输出
        outputs1 = self.bert(input_ids1)
        # 正确提取[CLS] token的隐藏状态 (shape: [batch_size, hidden_size])
        pooled_output1 = outputs1[0]

        # 处理第二个句子：同样提取[CLS] token的隐藏状态
        outputs2 = self.bert(input_ids2)
        pooled_output2 = outputs2[0]

        # 先应用LayerNorm进行正则化，再检查异常值
        pooled_output1 = self.layer_norm1(pooled_output1)
        pooled_output2 = self.layer_norm2(pooled_output2)

        # 检查池化后是否有异常值
        if torch.isnan(pooled_output1).any() or torch.isinf(pooled_output1).any():
            logging.warning("BERT输出1包含NaN或无穷值")
        if torch.isnan(pooled_output2).any() or torch.isinf(pooled_output2).any():
            logging.warning("BERT输出2包含NaN或无穷值")

        # 组合特征：拼接、相减、相乘（此时维度均为[batch_size, hidden_size]）
        combined_output = torch.cat(
            [pooled_output1, pooled_output2, torch.abs(pooled_output1 - pooled_output2)],
            dim=-1  # 在最后一个维度拼接，结果为[batch_size, 3*hidden_size]
        )
        combined_output = self.dropout(combined_output)

        # 分类器输出
        logits = self.classifier(combined_output)

        # 返回归一化
        return self.sigmoid(logits)