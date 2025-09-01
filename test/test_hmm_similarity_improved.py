import sys
import os
import logging
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity

# 添加项目根目录到Python路径
sys.path.append('../')
from utils import logger_init
from Tasks.TaskHMMForTextSimilarity import ModelConfig, HMMTextSimilarityModel

# 初始化日志
logger_init(log_file_name='test_hmm_similarity_improved', log_level=logging.INFO,
            log_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs'))


def test_same_sentence_similarity(model):
    """测试相同句子的相似度"""
    logging.info("\n===== 测试相同句子相似度 =====")
    test_cases = [
        "为什么都是还款失败呢",
        "不能借钱",
        "借款审核电话未接到",
        "为何审批没通过",
        "怎么才能是你们的受邀客户"
    ]

    similarities = []
    for text in test_cases:
        sim = model.predict_similarity(text, text)
        similarities.append(sim)
        logging.info(f"句子: '{text}' 与自身的相似度: {sim:.3f}")

    avg_sim = np.mean(similarities)
    logging.info(f"相同句子平均相似度: {avg_sim:.3f}")
    return avg_sim


def test_similar_sentence_similarity(model):
    """测试相似句子的相似度"""
    logging.info("\n===== 测试相似句子相似度 =====")
    test_cases = [
        ("为什么都是还款失败呢", "为什么还款总是失败"),
        ("不能借钱", "无法借款"),
        ("借款审核电话未接到", "没接到审核电话"),
        ("为何审批没通过", "为什么审批失败"),
        ("怎么才能是你们的受邀客户", "如何成为受邀客户")
    ]

    similarities = []
    for text1, text2 in test_cases:
        sim = model.predict_similarity(text1, text2)
        similarities.append(sim)
        logging.info(f"句子1: '{text1}'")
        logging.info(f"句子2: '{text2}'")
        logging.info(f"相似度: {sim:.3f}")

    avg_sim = np.mean(similarities)
    logging.info(f"相似句子平均相似度: {avg_sim:.3f}")
    return avg_sim


def test_different_sentence_similarity(model):
    """测试不同句子的相似度"""
    logging.info("\n===== 测试不同句子相似度 =====")
    test_cases = [
        ("为什么都是还款失败呢", "今天天气真好"),
        ("不能借钱", "我想吃苹果"),
        ("借款审核电话未接到", "这部电影很精彩"),
        ("为何审批没通过", "我喜欢打篮球"),
        ("怎么才能是你们的受邀客户", "明天要下雨")
    ]

    similarities = []
    for text1, text2 in test_cases:
        sim = model.predict_similarity(text1, text2)
        similarities.append(sim)
        logging.info(f"句子1: '{text1}'")
        logging.info(f"句子2: '{text2}'")
        logging.info(f"相似度: {sim:.3f}")

    avg_sim = np.mean(similarities)
    logging.info(f"不同句子平均相似度: {avg_sim:.3f}")
    return avg_sim


def test_model_performance(model, config):
    """测试模型在测试集上的性能"""
    logging.info("\n===== 测试模型在测试集上的性能 =====")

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
            batch_texts = []
            for i in range(x.size(1)):
                sample = x[:, i].cpu().numpy()
                sep_token_id = 102
                sep_indices = np.where(sample == sep_token_id)[0]
                if len(sep_indices) > 0:
                    sep_pos = sep_indices[0]
                    text1_ids = sample[:sep_pos + 1]
                    text2_ids = sample[sep_pos + 1:]
                else:
                    sep_pos = len(sample) // 2
                    text1_ids = sample[:sep_pos]
                    text2_ids = sample[sep_pos:]
                cls_token_id = 101
                sep_token_id = 102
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
    mse_loss = mean_squared_error(test_labels, test_predictions)
    logging.info(f"测试集MSE损失: {mse_loss:.3f}")

    # 计算R2分数
    r2 = r2_score(test_labels, test_predictions)
    logging.info(f"测试集R2分数: {r2:.3f}")

    # 计算平均绝对误差
    mae = mean_absolute_error(test_labels, test_predictions)
    logging.info(f"测试集平均绝对误差: {mae:.3f}")

    # 计算余弦相似度
    cos_sim = np.mean([cosine_similarity([[pred]], [[label]])[0][0] 
                      for pred, label in zip(test_predictions, test_labels)])
    logging.info(f"测试集余弦相似度: {cos_sim:.3f}")

    # 打印预测分布
    logging.info("\n预测相似度分布:")
    hist, bins = np.histogram(test_predictions, bins=10, range=(0, 1))
    for i in range(len(bins)-1):
        logging.info(f"区间 {bins[i]:.1f}-{bins[i+1]:.1f}: {hist[i]} 个样本")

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

    return mse_loss, r2, mae, cos_sim


def main():
    # 初始化配置和模型
    config = ModelConfig()
    model = HMMTextSimilarityModel(config)
    model_save_path = os.path.join(config.model_save_dir, 'hmm_similarity_model.pkl')

    # 加载模型
    if os.path.exists(model_save_path):
        model.load(model_save_path)
    else:
        logging.error(f"未找到模型文件: {model_save_path}")
        return

    # 运行测试
    same_sim = test_same_sentence_similarity(model)
    similar_sim = test_similar_sentence_similarity(model)
    different_sim = test_different_sentence_similarity(model)
    mse, r2, mae, cos_sim = test_model_performance(model, config)

    # 输出测试摘要
    logging.info("\n===== 测试摘要 =====")
    logging.info(f"相同句子平均相似度: {same_sim:.3f}")
    logging.info(f"相似句子平均相似度: {similar_sim:.3f}")
    logging.info(f"不同句子平均相似度: {different_sim:.3f}")
    logging.info(f"测试集MSE损失: {mse:.3f}")
    logging.info(f"测试集R2分数: {r2:.3f}")
    logging.info(f"测试集平均绝对误差: {mae:.3f}")
    logging.info(f"测试集余弦相似度: {cos_sim:.3f}")


if __name__ == '__main__':
    main()