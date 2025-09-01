#!/usr/bin/env python3
# -*- coding: utf-8 -*-"""


import sys
import os
import torch
import logging
import numpy as np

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
        # 定义词汇表目录
        self.vocab_path = os.path.join(self.pretrained_model_dir, 'vocab.txt')
        # 定义测试数据缓存文件路径
        self.cache_test_file_path = os.path.join(self.project_dir, 'data', 'similardata', 'cache_test_max_sen_lenNone.pt')
        # 定义训练后的模型目录
        self.model_save_dir = os.path.join(self.project_dir, 'cache')
        self.model_save_path = os.path.join(self.model_save_dir, 'similarity_model.pt')
        # 日志
        self.logs_save_dir = os.path.join(self.project_dir, 'logs')
        logger_init(log_file_name='similarity_test', log_level=logging.INFO,
                    log_dir=self.logs_save_dir)

        # 导入原始bert中的配置参数
        bert_config_path = os.path.join(self.pretrained_model_dir, "config.json")
        bert_config = BertConfig.from_json_file(bert_config_path)
        for key, value in bert_config.__dict__.items():
            self.__dict__[key] = value
        # 打印当前配置到日志文件
        logging.info(" ### 将当前配置打印到日志文件中 ")
        for key, value in self.__dict__.items():
            logging.info(f"### {key} = {value}")


def test_text_similarity(config):
    # 检查缓存文件是否存在
    if not os.path.exists(config.cache_test_file_path):
        logging.error(f"缓存文件不存在: {config.cache_test_file_path}")
        return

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

    # 加载缓存的测试数据
    logging.info(f"## 开始加载缓存的测试数据: {config.cache_test_file_path}")
    try:
        test_data = torch.load(config.cache_test_file_path)
        logging.info(f"## 成功加载缓存数据，数据长度: {len(test_data)}")
        
        # 添加测试数据类型检查
        if not isinstance(test_data, (list, tuple, torch.Tensor, np.ndarray)):
            logging.error(f"## 测试数据不是预期的可迭代类型，而是: {type(test_data)}")
            return
        
        # 增强数据验证：检查测试数据是否是列表或元组，且每个元素都是列表/元组/张量
        if isinstance(test_data, (list, tuple)):
            invalid_samples = [i for i, item in enumerate(test_data) if not isinstance(item, (list, tuple, torch.Tensor, np.ndarray))]
            if invalid_samples:
                logging.warning(f"## 测试数据中存在 {len(invalid_samples)} 个无效样本，索引: {invalid_samples}")
                # 可选：过滤掉无效样本
                filtered_test_data = [item for i, item in enumerate(test_data) if i not in invalid_samples]
                logging.info(f"## 过滤后有效样本数: {len(filtered_test_data)}")
                test_data = filtered_test_data
        elif isinstance(test_data, (torch.Tensor, np.ndarray)):
            if test_data.dim() < 2:
                logging.error(f"## 测试数据张量维度不足，需要至少2维，当前: {test_data.dim()}维")
                return
    except Exception as e:
        logging.error(f"## 加载缓存数据失败: {str(e)}")
        return

    # 初始化tokenizer
    tokenizer = BertTokenizer.from_pretrained(config.pretrained_model_dir)
    sep_token_id = tokenizer.sep_token_id

    # 测试模型
    model.eval()
    with torch.no_grad():
        logging.info("## 开始测试文本相似度")
        similarities = []
        valid_samples = 0
        invalid_samples_count = 0
        # 取前10个样本进行测试
        for i, sample in enumerate(test_data[:10]):
            # 检查sample是否可下标访问
            if not isinstance(sample, (list, tuple, torch.Tensor, np.ndarray)):
                logging.warning(f"## 样本 {i} 不是可下标访问的对象，类型: {type(sample)}，值: {str(sample)[:100]}，跳过")
                invalid_samples_count += 1
                continue
            
            # 检查sample是否有足够的元素
            try:
                sample_len = len(sample)
            except (TypeError, AttributeError):
                logging.warning(f"## 样本 {i} 无法获取长度，类型: {type(sample)}，值: {str(sample)[:100]}，跳过")
                invalid_samples_count += 1
                continue
                
            if sample_len < 3:
                logging.warning(f"## 样本 {i} 元素不足，长度: {sample_len}，值: {str(sample)[:100]}，跳过")
                invalid_samples_count += 1
                continue

            # 样本通常包含input_ids, token_type_ids, labels
            try:
                input_ids = sample[0]
                token_type_ids = sample[1]
                label = sample[2]
            except (IndexError, TypeError) as e:
                logging.error(f"## 访问样本 {i} 元素时出错: {str(e)}")
                continue

            # 分割句子对
            # 找到第一个[SEP]标记的位置
            try:
                # 确保input_ids是张量
                if not isinstance(input_ids, torch.Tensor):
                    # 尝试转换为张量
                    try:
                        input_ids_tensor = torch.tensor(input_ids)
                    except Exception as e:
                        logging.error(f"## 样本 {i} 的input_ids无法转换为张量: {str(e)}，input_ids类型: {type(input_ids)}，值: {str(input_ids)[:100]}")
                        continue
                else:
                    input_ids_tensor = input_ids
                
                # 检查input_ids_tensor是否为0维张量
                if input_ids_tensor.dim() == 0:
                    logging.warning(f"## 样本 {i} 的input_ids是标量张量，值: {input_ids_tensor.item()}，跳过")
                    continue
                      
                sep_mask = (input_ids_tensor == sep_token_id)
                
                # 检查sep_mask是否是张量
                if not isinstance(sep_mask, torch.Tensor):
                    logging.warning(f"## 样本 {i} 中sep_mask不是张量，类型: {type(sep_mask)}，跳过")
                    continue
                      
                sep_indices = sep_mask.nonzero()
                
                # 检查sep_indices是否为空
                if sep_indices.numel() == 0:
                    logging.warning(f"## 样本 {i} 中未找到[SEP]标记，input_ids: {str(input_ids_tensor)[:100]}，跳过")
                    continue
                      
                # 确保我们可以获取有效的sep_pos
                if sep_indices.dim() >= 2 and sep_indices.size(0) > 0 and sep_indices.size(1) > 0:
                    sep_pos = sep_indices[0][0].item()
                    # 确保sep_pos是有效的整数
                    if not isinstance(sep_pos, int):
                        logging.warning(f"## 样本 {i} 中[SEP]标记位置不是整数: {type(sep_pos)}，值: {sep_pos}，跳过")
                        continue
                    
                    # 确保sep_pos在有效范围内
                    if sep_pos < 0 or sep_pos >= input_ids_tensor.size(0):
                        logging.warning(f"## 样本 {i} 中[SEP]标记位置超出范围: {sep_pos}，input_ids长度: {input_ids_tensor.size(0)}，跳过")
                        continue
                    
                    input_ids1 = input_ids_tensor[:sep_pos + 1].unsqueeze(1)  # [seq_len, 1]
                    input_ids2 = input_ids_tensor[sep_pos + 1:].unsqueeze(1)  # [seq_len, 1]
                else:
                    logging.warning(f"## 样本 {i} 中[SEP]标记位置格式异常，sep_indices形状: {sep_indices.shape}，值: {str(sep_indices)[:100]}，跳过")
                    continue
            except Exception as e:
                logging.error(f"## 处理样本 {i} 时出错: {str(e)}，样本值: {str(sample)[:100]}")
                continue

            # 预测相似度
            try:
                similarity = model(input_ids1, input_ids2)
                similarities.append(similarity.item())
                valid_samples += 1

                # 打印结果
                sentence1 = tokenizer.decode(input_ids1.squeeze(), skip_special_tokens=True)
                sentence2 = tokenizer.decode(input_ids2.squeeze(), skip_special_tokens=True)
                logging.info(f"\n样本 {i+1}:")
                logging.info(f"句子1: {sentence1}")
                logging.info(f"句子2: {sentence2}")
                logging.info(f"真实标签: {label.item() if hasattr(label, 'item') else label}")
                logging.info(f"预测相似度: {similarity.item():.4f}")
            except Exception as e:
                logging.error(f"## 预测样本 {i} 相似度时出错: {str(e)}")
                continue

        if similarities:
            avg_similarity = sum(similarities) / len(similarities)
            logging.info(f"\n## 测试完成，平均相似度: {avg_similarity:.4f}")
            logging.info(f"## 有效样本数量: {valid_samples}")
            logging.info(f"## 无效样本数量: {invalid_samples_count}")
        else:
            logging.warning("## 没有有效的测试样本")
            logging.info(f"## 无效样本数量: {invalid_samples_count}")
            # 尝试打印测试数据的前几个元素，帮助调试
            try:
                logging.info(f"## 测试数据类型: {type(test_data)}")
                logging.info(f"## 测试数据长度: {len(test_data) if hasattr(test_data, '__len__') else '不可用'}")
                if hasattr(test_data, '__len__') and len(test_data) > 0:
                    logging.info(f"## 测试数据前3个元素类型: {[type(item) for item in test_data[:3]]}")
                    for j, item in enumerate(test_data[:3]):
                        if isinstance(item, (list, tuple)):
                            logging.info(f"## 样本 {j} 长度: {len(item)}，元素类型: {[type(elem) for elem in item]}")
                            # 打印第一个元素的前几个值
                            if len(item) > 0:
                                logging.info(f"## 样本 {j} 第一个元素前5个值: {str(item[0][:5] if hasattr(item[0], '__getitem__') else item[0])[:100]}")
                        elif isinstance(item, torch.Tensor):
                            logging.info(f"## 样本 {j} 是张量，形状: {item.shape}")
                            logging.info(f"## 样本 {j} 张量前5个值: {str(item[:5] if item.numel() > 0 else '空张量')[:100]}")
                        elif isinstance(item, np.ndarray):
                            logging.info(f"## 样本 {j} 是numpy数组，形状: {item.shape}")
                            logging.info(f"## 样本 {j} 数组前5个值: {str(item[:5] if item.size > 0 else '空数组')[:100]}")
                        else:
                            logging.info(f"## 样本 {j} 无法识别，类型: {type(item)}，值: {str(item)[:100]}")
                            # 尝试检查是否是数值类型
                            if isinstance(item, (int, float)):
                                logging.info(f"## 样本 {j} 是数值类型: {item}")
                            # 尝试获取更多信息
                            try:
                                item_repr = repr(item)
                                logging.info(f"## 样本 {j} 详细表示: {item_repr[:100]}")
                            except:
                                pass
            except Exception as e:
                logging.error(f"## 打印测试数据信息时出错: {str(e)}")
                # 尝试捕获更多信息
                try:
                    logging.error(f"## 测试数据异常类型: {type(test_data)}")
                    logging.error(f"## 测试数据异常值: {str(test_data)[:100]}")
                except:
                    pass


if __name__ == '__main__':
    config = ModelConfig()
    test_text_similarity(config)