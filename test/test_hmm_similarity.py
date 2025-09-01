import sys
import os
import logging
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity

# 添加项目根目录到Python路径
sys.path.append('../')
from Tasks.TaskHMMForTextSimilarity import ModelConfig, HMMTextSimilarityModel
from utils import logger_init

# 初始化日志
logger_init(log_file_name='test_hmm_similarity', log_level=logging.INFO,
            log_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs'))


def test_same_sentence_similarity():
    """测试相同句子的相似度预测"""
    config = ModelConfig()
    model = HMMTextSimilarityModel(config)
    model_save_path = os.path.join(config.model_save_dir, 'hmm_similarity_model.pkl')

    # 加载模型
    if os.path.exists(model_save_path):
        model.load(model_save_path)
        logging.info(f"模型已从: {model_save_path} 加载")
    else:
        logging.error(f"未找到模型文件: {model_save_path}")
        return

    # 测试相同句子
    test_sentences = [
        ("微粒贷有客服电话吗", "微粒贷有客服电话吗"),  # 完全相同
        ("多久可以提升信用额付", "多久才能提额"),        # 意思相同
        ("上面显示综合评估未通过是麻意思？微粒贷介绍", "为什么总是通不过"),  # 相关但不同
        ("700块逾期一天", "不可以申请推迟一天，不算逾期的吗"),  # 相关但不同
        ("开通微粒货要开通财富通", "/难过开通微粒贷")  # 相关但不同
    ]

    logging.info("\n测试相同/相似句子相似度:")
    for text1, text2 in test_sentences:
        similarity = model.predict_similarity(text1, text2)
        logging.info(f"句子1: {text1}")
        logging.info(f"句子2: {text2}")
        logging.info(f"预测相似度: {similarity:.3f}\n")


def test_model_performance():
    """测试模型在测试集上的性能"""
    config = ModelConfig()
    model = HMMTextSimilarityModel(config)
    model_save_path = os.path.join(config.model_save_dir, 'hmm_similarity_model.pkl')

    # 加载模型
    if os.path.exists(model_save_path):
        model.load(model_save_path)
        logging.info(f"模型已从: {model_save_path} 加载")
    else:
        logging.error(f"未找到模型文件: {model_save_path}")
        return

    # 加载测试数据
    from utils import LoadPairSentenceClassificationDataset
    data_loader = LoadPairSentenceClassificationDataset(
        vocab_path=os.path.join(config.project_dir, 'bert_base_chinese', 'vocab.txt'),
        tokenizer=lambda x: x,
        batch_size=config.batch_size,
        max_sen_len=config.max_sen_len,
        split_sep=config.split_sep,
        max_position_embeddings=512,
        pad_index=0
    )

    test_iter = data_loader.load_train_val_test_data(test_file_path=config.test_file_path,
                                                     only_test=True)

    # 准备测试数据
    def prepare_text_data(data_iter, data_loader):
        texts = []
        labels = []
        for x, seg, y in data_iter:
            # x是token ID序列，需要转换回文本
            batch_texts = []
            for i in range(x.size(1)):
                # 获取单个样本
                sample = x[:, i].cpu().numpy()
                # 找到SEP标记的位置
                sep_token_id = 102  # 默认SEP标记ID
                sep_indices = np.where(sample == sep_token_id)[0]
                if len(sep_indices) > 0:
                    sep_pos = sep_indices[0]
                    text1_ids = sample[:sep_pos + 1]
                    text2_ids = sample[sep_pos + 1:]
                else:
                    # 如果没有找到SEP，平均分割
                    sep_pos = len(sample) // 2
                    text1_ids = sample[:sep_pos]
                    text2_ids = sample[sep_pos:]
                # 转换为文本，跳过PAD、CLS和SEP标记
                cls_token_id = 101  # CLS标记ID
                sep_token_id = 102  # SEP标记ID
                text1 = ''.join([data_loader.vocab.itos[idx] for idx in text1_ids 
                                if idx != data_loader.PAD_IDX and idx != cls_token_id and idx != sep_token_id])
                text2 = ''.join([data_loader.vocab.itos[idx] for idx in text2_ids 
                                if idx != data_loader.PAD_IDX and idx != cls_token_id and idx != sep_token_id])
                batch_texts.append((text1, text2))
            texts.extend(batch_texts)
            labels.extend(y.cpu().numpy())
        return texts, np.array(labels)

    test_texts, test_labels = prepare_text_data(test_iter, data_loader)

    # 预测
    test_predictions = model.batch_predict(test_texts)

    # 评估
    mse_loss = np.mean((test_predictions - test_labels) ** 2)
    logging.info(f"测试集MSE损失: {mse_loss:.3f}")

    # 计算R2分数
    r2 = r2_score(test_labels, test_predictions)
    logging.info(f"测试集R2分数: {r2:.3f}")

    # 计算平均绝对误差
    mae = mean_absolute_error(test_labels, test_predictions)
    logging.info(f"测试集平均绝对误差: {mae:.3f}")

    # 打印一些预测示例
    sample_indices = np.random.choice(len(test_texts), min(5, len(test_texts)), replace=False)
    logging.info("\n预测示例:")
    for i in sample_indices:
        text1, text2 = test_texts[i]
        pred = test_predictions[i]
        true_label = test_labels[i]
        logging.info(f"句子1: {text1}")
        logging.info(f"句子2: {text2}")
        logging.info(f"预测相似度: {pred:.3f}, 真实相似度: {true_label:.3f}\n")


if __name__ == '__main__':
    # 测试相同句子的相似度
    test_same_sentence_similarity()
    
    # 测试模型在测试集上的性能
    test_model_performance()