import sys
import os
import logging
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import r2_score, mean_absolute_error
import jieba
import torch
from copy import deepcopy

# 添加项目根目录到Python路径
sys.path.append('../')
from utils import LoadPairSentenceClassificationDataset
from utils import logger_init


class ModelConfig:
    def __init__(self):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # 定义数据文件目录
        self.dataset_dir = os.path.join(self.project_dir, 'data', 'similardata')
        # 训练数据集
        self.train_file_path = os.path.join(self.dataset_dir, 'train.csv')
        # 验证数据集
        self.val_file_path = os.path.join(self.dataset_dir, 'dev.csv')
        # 测试数据集
        self.test_file_path = os.path.join(self.dataset_dir, 'test.csv')
        # 训练后的模型目录
        self.model_save_dir = os.path.join(self.project_dir, 'cache')
        # 日志
        self.logs_save_dir = os.path.join(self.project_dir, 'logs')
        # 数据集分隔符
        self.split_sep = ','

        self.is_sample_shuffle = True
        self.batch_size = 32
        self.max_sen_len = None
        self.num_labels = 1  # 相似度任务通常是回归问题
        self.epochs = 10
        self.model_val_per_epoch = 2
        logger_init(log_file_name='template_match_similarity', log_level=logging.INFO,
                    log_dir=self.logs_save_dir)
        if not os.path.exists(self.model_save_dir):
            os.makedirs(self.model_save_dir)

        # 模板匹配相关参数
        self.min_df = 3  # TF-IDF中的min_df参数，忽略出现次数少于3次的词
        self.max_df = 0.9  # TF-IDF中的max_df参数，过滤出现频率高于90%的词
        self.use_idf = True  # 是否使用IDF加权
        self.ngram_range = (1, 2)  # 考虑1元词和2元词

        # 打印当前配置到日志文件
        logging.info(" ### 将当前配置打印到日志文件中 ")
        for key, value in self.__dict__.items():
            logging.info(f"### {key} = {value}")


class TemplateMatchModel:
    def __init__(self, config):
        self.config = config
        # 初始化TF-IDF向量器
        self.vectorizer = TfidfVectorizer(
            min_df=config.min_df,
            max_df=config.max_df,
            use_idf=config.use_idf,
            ngram_range=config.ngram_range,
            tokenizer=self.tokenize
        )
        self.is_fitted = False

    def tokenize(self, text):
        # 使用jieba分词并去除停用词
        import jieba
        # 加载停用词表
        stop_words = set()
        try:
            with open(os.path.join(self.config.project_dir, 'utils', 'stopwords.txt'), 'r', encoding='utf-8') as f:
                stop_words = set([line.strip() for line in f])
        except FileNotFoundError:
            logging.warning("未找到停用词表，将不进行停用词过滤")
        # 分词并过滤停用词和空格
        words = jieba.cut(text)
        return [word for word in words if word.strip() and word not in stop_words]

    def fit(self, texts):
        # 训练TF-IDF模型
        logging.info("开始训练TF-IDF向量器...")
        start_time = time.time()
        self.vectorizer.fit(texts)
        self.is_fitted = True
        end_time = time.time()
        logging.info(f"TF-IDF向量器训练完成，耗时: {(end_time - start_time):.3f}s")
        return self

    def save(self, path):
        # 保存模型
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        logging.info(f"模型已保存至: {path}")

    def load(self, path):
        # 加载模型
        import pickle
        with open(path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        self.is_fitted = True
        logging.info(f"模型已从: {path} 加载")
        return self

    def predict_similarity(self, text1, text2):
        # 确保模型已训练
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")

        # 转换文本为向量
        vectors = self.vectorizer.transform([text1, text2])

        # 计算余弦相似度
        similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

        return similarity

    def batch_predict(self, text_pairs):
        # 批量预测相似度
        similarities = []
        for text1, text2 in text_pairs:
            sim = self.predict_similarity(text1, text2)
            similarities.append(sim)
        return np.array(similarities)


def prepare_text_data(data_iter, data_loader):
    # 从数据迭代器中提取文本数据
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


def train(config):
    # 初始化模型
    model = TemplateMatchModel(config)
    model_save_path = os.path.join(config.model_save_dir, 'template_match_model.pkl')

    # 加载数据
    logging.info("加载数据...")
    data_loader = LoadPairSentenceClassificationDataset(
        vocab_path=os.path.join(config.project_dir, 'bert_base_chinese', 'vocab.txt'),
        tokenizer=lambda x: x,  # 这里不需要tokenize，因为我们会使用原始文本
        batch_size=config.batch_size,
        max_sen_len=config.max_sen_len,
        split_sep=config.split_sep,
        max_position_embeddings=512,  # 默认值
        pad_index=0  # 默认PAD_IDX
    )

    train_iter, test_iter, val_iter = \
        data_loader.load_train_val_test_data(config.train_file_path,
                                             config.val_file_path,
                                             config.test_file_path)

    # 准备训练数据
    logging.info("准备训练数据...")
    train_texts, train_labels = prepare_text_data(train_iter, data_loader)

    # 提取所有文本用于训练TF-IDF
    all_texts = []
    for text1, text2 in train_texts:
        all_texts.append(text1)
        all_texts.append(text2)

    # 训练模型
    model.fit(all_texts)

    # 保存模型
    model.save(model_save_path)

    # 评估模型
    val_texts, val_labels = prepare_text_data(val_iter, data_loader)
    val_predictions = model.batch_predict(val_texts)

    # 计算MSE损失
    mse_loss = np.mean((val_predictions - val_labels) ** 2)
    logging.info(f"验证集MSE损失: {mse_loss:.3f}")

    # 计算R2分数
    r2 = r2_score(val_labels, val_predictions)
    logging.info(f"验证集R2分数: {r2:.3f}")

    # 计算平均绝对误差
    mae = mean_absolute_error(val_labels, val_predictions)
    logging.info(f"验证集平均绝对误差: {mae:.3f}")

    # 计算余弦相似度作为评估指标
    cos_sim = np.mean([cosine_similarity([[pred]], [[label]])[0][0] \
                      for pred, label in zip(val_predictions, val_labels)])
    logging.info(f"验证集余弦相似度: {cos_sim:.3f}")



def inference(config):
    # 初始化模型
    model = TemplateMatchModel(config)
    model_save_path = os.path.join(config.model_save_dir, 'template_match_model.pkl')

    # 加载模型
    if os.path.exists(model_save_path):
        model.load(model_save_path)
    else:
        logging.error(f"未找到模型文件: {model_save_path}")
        return

    # 加载测试数据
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

    cos_sim = np.mean([cosine_similarity([[pred]], [[label]])[0][0] \
                      for pred, label in zip(test_predictions, test_labels)])
    logging.info(f"测试集余弦相似度: {cos_sim:.3f}")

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
    model_config = ModelConfig()
    train(model_config)
    inference(model_config)