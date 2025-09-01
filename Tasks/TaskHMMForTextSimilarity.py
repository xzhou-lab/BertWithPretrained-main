import sys
import os
import logging
import numpy as np
import time
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity
import jieba
from copy import deepcopy

# 添加项目根目录到Python路径
sys.path.append('../')
from utils import LoadPairSentenceClassificationDataset
from utils import logger_init

# 尝试导入hmmlearn库
try:
    from hmmlearn import hmm
except ImportError:
    logging.error("未找到hmmlearn库，请安装: pip install hmmlearn")
    raise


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
        logger_init(log_file_name='hmm_similarity', log_level=logging.INFO,
                    log_dir=self.logs_save_dir)
        if not os.path.exists(self.model_save_dir):
            os.makedirs(self.model_save_dir)

        # HMM相关参数
        self.n_components = 5  # 隐含状态数量
        self.covariance_type = 'diag'  # 协方差类型
        self.n_iter = 100  # 训练迭代次数
        self.feature_dim = 100  # 特征维度，这里使用词向量的维度

        # 打印当前配置到日志文件
        logging.info(" ### 将当前配置打印到日志文件中 ")
        for key, value in self.__dict__.items():
            logging.info(f"### {key} = {value}")


class HMMTextSimilarityModel:
    def __init__(self, config):
        self.config = config
        # 初始化HMM模型
        self.models = {}  # 存储每个句子类别的HMM模型
        self.vocab = None  # 词汇表
        self.word_vectors = {}  # 词向量

    def tokenize(self, text):
        # 使用jieba分词并去除停用词
        stop_words = set()
        try:
            with open(os.path.join(self.config.project_dir, 'utils', 'stopwords.txt'), 'r', encoding='utf-8') as f:
                stop_words = set([line.strip() for line in f])
        except FileNotFoundError:
            logging.warning("未找到停用词表，将不进行停用词过滤")
        # 分词并过滤停用词和空格
        words = jieba.cut(text)
        return [word for word in words if word.strip() and word not in stop_words]

    def build_vocab(self, texts):
        # 构建词汇表
        vocab = set()
        for text in texts:
            words = self.tokenize(text)
            vocab.update(words)
        self.vocab = {word: idx for idx, word in enumerate(vocab)}
        logging.info(f"词汇表大小: {len(self.vocab)}")

    def train_word_vectors(self, texts):
        # 使用基于词频的词向量初始化
        # 统计词频
        word_freq = {}
        for text in texts:
            words = self.tokenize(text)
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # 按词频降序排序
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        # 初始化词向量 (使用位置编码的变体)
        for idx, (word, freq) in enumerate(sorted_words):
            # 使用sin和cos函数生成位置编码
            position = idx / len(sorted_words)
            vec = np.array([np.sin(position * 10000 ** (i / self.config.feature_dim)) if i % 2 == 0 else
                            np.cos(position * 10000 ** ((i-1) / self.config.feature_dim))
                            for i in range(self.config.feature_dim)])
            # 词频越高，向量模长越大
            vec = vec * (freq / max(word_freq.values()))
            self.word_vectors[word] = vec
        
        logging.info(f"词向量训练完成，词汇表大小: {len(self.word_vectors)}")

    def sentence_to_vector(self, text):
        # 将句子转换为向量表示
        words = self.tokenize(text)
        if not words:
            return np.zeros(self.config.feature_dim)
        # 计算词向量的平均值作为句子向量
        vectors = [self.word_vectors.get(word, np.zeros(self.config.feature_dim)) for word in words]
        return np.mean(vectors, axis=0)

    def fit(self, text_pairs, labels):
        # 训练HMM模型
        logging.info("开始训练HMM模型...")
        start_time = time.time()

        # 提取所有文本
        all_texts = []
        for text1, text2 in text_pairs:
            all_texts.append(text1)
            all_texts.append(text2)

        # 构建词汇表和训练词向量
        self.build_vocab(all_texts)
        self.train_word_vectors(all_texts)

        # 为不同相似度范围训练HMM模型
        # 将相似度分为几个区间
        bins = np.linspace(0, 1, 6)  # 0-0.2, 0.2-0.4, ..., 0.8-1.0
        bin_indices = np.digitize(labels, bins) - 1

        # 检查数据分布
        for bin_idx in range(len(bins)-1):
            count = np.sum(bin_indices == bin_idx)
            logging.info(f"相似度区间 {bins[bin_idx]:.1f}-{bins[bin_idx+1]:.1f} 有 {count} 个样本")

        # 为每个区间训练一个HMM模型
        for bin_idx in range(len(bins)-1):
            bin_texts = []
            for i, (text1, text2) in enumerate(text_pairs):
                if bin_indices[i] == bin_idx:
                    bin_texts.append(text1)
                    bin_texts.append(text2)

            # 如果当前区间没有数据，但相邻区间有数据，尝试共享数据
            if not bin_texts:
                logging.warning(f"相似度区间 {bins[bin_idx]:.1f}-{bins[bin_idx+1]:.1f} 没有足够的训练数据")
                # 尝试使用相邻区间的数据
                neighbor_bin_idx = bin_idx - 1 if bin_idx > 0 else bin_idx + 1
                neighbor_bin_texts = []
                for i, (text1, text2) in enumerate(text_pairs):
                    if bin_indices[i] == neighbor_bin_idx:
                        neighbor_bin_texts.append(text1)
                        neighbor_bin_texts.append(text2)
                if neighbor_bin_texts:
                    logging.info(f"使用相邻区间 {bins[neighbor_bin_idx]:.1f}-{bins[neighbor_bin_idx+1]:.1f} 的数据训练当前区间模型")
                    bin_texts = neighbor_bin_texts
                else:
                    logging.warning(f"相似度区间 {bins[bin_idx]:.1f}-{bins[bin_idx+1]:.1f} 及相邻区间均无数据，跳过")
                    continue

            # 准备训练数据
            X = []
            lengths = []
            # 使用多种窗口大小提取特征
            window_sizes = [2, 3, 4]
            
            for text in bin_texts:
                words = self.tokenize(text)
                if not words:
                    continue
                
                # 为每个窗口大小提取特征
                for window_size in window_sizes:
                    if len(words) >= window_size:
                        features = []
                        for i in range(len(words) - window_size + 1):
                            window = words[i:i+window_size]
                            window_vector = np.mean([self.word_vectors.get(word, np.zeros(self.config.feature_dim)) for word in window], axis=0)
                            features.append(window_vector)
                        if features:
                            X.extend(features)
                            lengths.append(len(features))

            if not X:
                logging.warning(f"相似度区间 {bins[bin_idx]:.1f}-{bins[bin_idx+1]:.1f} 无法提取有效特征，跳过")
                continue

            # 训练HMM模型
            try:
                model = hmm.GaussianHMM(n_components=self.config.n_components,
                                        covariance_type=self.config.covariance_type,
                                        n_iter=self.config.n_iter)
                model.fit(X, lengths)
                self.models[bin_idx] = model
                logging.info(f"训练完成相似度区间 {bins[bin_idx]:.1f}-{bins[bin_idx+1]:.1f} 的HMM模型")
            except Exception as e:
                logging.error(f"训练相似度区间 {bins[bin_idx]:.1f}-{bins[bin_idx+1]:.1f} 的HMM模型失败: {e}")
                # 尝试使用不同的参数重新训练
                try:
                    model = hmm.GaussianHMM(n_components=max(2, self.config.n_components-1),
                                            covariance_type='full' if self.config.covariance_type == 'diag' else 'diag',
                                            n_iter=self.config.n_iter)
                    model.fit(X, lengths)
                    self.models[bin_idx] = model
                    logging.info(f"使用替代参数训练完成相似度区间 {bins[bin_idx]:.1f}-{bins[bin_idx+1]:.1f} 的HMM模型")
                except Exception as e2:
                    logging.error(f"使用替代参数训练相似度区间 {bins[bin_idx]:.1f}-{bins[bin_idx+1]:.1f} 的HMM模型也失败: {e2}")

        # 如果没有模型被成功训练，创建一个默认模型
        if not self.models:
            logging.warning("所有区间模型训练失败，创建默认模型")
            # 使用所有文本创建一个默认模型
            X = []
            lengths = []
            window_sizes = [2, 3, 4]
            for text in all_texts:
                words = self.tokenize(text)
                if not words:
                    continue
                for window_size in window_sizes:
                    if len(words) >= window_size:
                        features = []
                        for i in range(len(words) - window_size + 1):
                            window = words[i:i+window_size]
                            window_vector = np.mean([self.word_vectors.get(word, np.zeros(self.config.feature_dim)) for word in window], axis=0)
                            features.append(window_vector)
                        if features:
                            X.extend(features)
                            lengths.append(len(features))
            if X:
                try:
                    model = hmm.GaussianHMM(n_components=3,
                                            covariance_type='diag',
                                            n_iter=50)
                    model.fit(X, lengths)
                    self.models[0] = model
                    logging.info("创建默认HMM模型成功")
                except Exception as e:
                    logging.error(f"创建默认HMM模型失败: {e}")

        end_time = time.time()
        logging.info(f"HMM模型训练完成，耗时: {(end_time - start_time):.3f}s, 成功训练的模型数量: {len(self.models)}")
        return self

    def save(self, path):
        # 保存模型
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'vocab': self.vocab,
                'word_vectors': self.word_vectors,
                'config': self.config
            }, f)
        logging.info(f"模型已保存至: {path}")

    def load(self, path):
        # 加载模型
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.models = data['models']
            self.vocab = data['vocab']
            self.word_vectors = data['word_vectors']
            # 更新配置
            for key, value in data['config'].__dict__.items():
                setattr(self.config, key, value)
        logging.info(f"模型已从: {path} 加载")
        return self

    def predict_similarity(self, text1, text2):
        # 计算两个句子的相似度
        # 1. 将句子转换为特征向量序列
        words1 = self.tokenize(text1)
        words2 = self.tokenize(text2)

        if not words1 or not words2:
            return 0.0

        # 提取特征 - 动态窗口大小
        min_window = 2
        max_window = 4
        window_sizes = range(min_window, max_window + 1)
        features1 = []
        features2 = []
        
        for window_size in window_sizes:
            # 句子1特征
            for i in range(len(words1) - window_size + 1):
                window = words1[i:i+window_size]
                window_vector = np.mean([self.word_vectors.get(word, np.zeros(self.config.feature_dim)) for word in window], axis=0)
                features1.append(window_vector)
            
            # 句子2特征
            for i in range(len(words2) - window_size + 1):
                window = words2[i:i+window_size]
                window_vector = np.mean([self.word_vectors.get(word, np.zeros(self.config.feature_dim)) for word in window], axis=0)
                features2.append(window_vector)

        if not features1 or not features2:
            return 0.0

        # 2. 计算每个模型的分数
        scores = []
        bins = np.linspace(0, 1, 6)
        
        # 检查模型是否为空
        if not self.models:
            logging.warning("模型字典为空，返回默认相似度 0.5")
            return 0.5
            
        for bin_idx, model in self.models.items():
            try:
                # 计算句子1的对数概率
                score1 = model.score(features1)
                # 计算句子2的对数概率
                score2 = model.score(features2)
                
                # 计算概率差的归一化值
                prob_diff = abs(score1 - score2)
                # 为每个模型计算一个权重分数（结合概率差和区间距离）
                bin_center = (bins[bin_idx] + bins[bin_idx+1]) / 2
                # 我们希望找到既能很好地拟合两个句子又对应合理相似度值的模型
                scores.append((bin_idx, prob_diff, bin_center))
            except Exception as e:
                logging.warning(f"模型 {bin_idx} 预测失败: {e}")
                continue

        if not scores:
            logging.warning("所有模型预测失败，返回默认相似度 0.5")
            return 0.5

        # 3. 找到概率差最小的模型对应的相似度区间
        scores.sort(key=lambda x: x[1])
        best_bin_idx = scores[0][0]
        best_bin_center = scores[0][2]

        # 4. 细粒度调整：根据概率差调整相似度值
        best_prob_diff = scores[0][1]
        max_prob_diff = max([s[1] for s in scores]) if len(scores) > 1 else 1.0
        
        # 归一化概率差 (0表示最好，1表示最差)
        norm_diff = min(best_prob_diff / max_prob_diff, 1.0)
        
        # 根据归一化差异调整相似度值
        bin_min = bins[best_bin_idx]
        bin_max = bins[best_bin_idx+1]
        bin_range = bin_max - bin_min
        
        # 改进的调整公式，增加多样性
        # 如果概率差很小，我们更接近区间的中间值
        # 如果概率差很大，我们更接近区间的边界
        similarity = bin_min + bin_range * (0.5 + (0.5 - norm_diff) * 0.5)
        
        # 添加额外的随机性来避免所有预测值相同
        # 仅在概率差非常小时添加微小的随机扰动
        if norm_diff < 0.1:
            similarity += (np.random.random() - 0.5) * 0.1 * bin_range
        
        # 确保相似度在0-1范围内
        similarity = max(0.0, min(1.0, similarity))

        # 日志记录模型选择和概率差
        logging.debug(f"选择模型区间: {bin_min:.2f}-{bin_max:.2f}, 概率差: {best_prob_diff:.2f}, 归一化差异: {norm_diff:.2f}")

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
    model = HMMTextSimilarityModel(config)
    model_save_path = os.path.join(config.model_save_dir, 'hmm_similarity_model.pkl')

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

    # 训练模型
    model.fit(train_texts, train_labels)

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
    model = HMMTextSimilarityModel(config)
    model_save_path = os.path.join(config.model_save_dir, 'hmm_similarity_model.pkl')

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