import sys
import os
import logging
import torch
import time
from copy import deepcopy
from transformers import BertTokenizer, get_scheduler

# 添加项目根目录到Python路径
sys.path.append('../')
from model import BertConfig
from model.DownstreamTasks.BertForTextSimilarity import BertForTextSimilarity
from utils import LoadPairSentenceClassificationDataset
from utils import logger_init


class ModelConfig:
    def __init__(self):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # 定义数据文件目录
        self.dataset_dir = os.path.join(self.project_dir, 'data', 'similardata')
        # 定义预训练模型目录
        self.pretrained_model_dir = os.path.join(self.project_dir, "bert_base_chinese")
        # 定义词汇表目录
        self.vocab_path = os.path.join(self.pretrained_model_dir, 'vocab.txt')
        # 定义训练所用设备
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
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
        self.learning_rate = 1e-06  # 降低学习率以提高数值稳定性
        self.max_sen_len = None
        self.num_labels = 1  # 相似度任务通常是回归问题
        self.epochs = 10
        self.model_val_per_epoch = 2
        logger_init(log_file_name='similarity', log_level=logging.INFO,
                    log_dir=self.logs_save_dir)
        if not os.path.exists(self.model_save_dir):
            os.makedirs(self.model_save_dir)

        # 导入原始bert中的配置参数
        bert_config_path = os.path.join(self.pretrained_model_dir, "config.json")
        bert_config = BertConfig.from_json_file(bert_config_path)
        for key, value in bert_config.__dict__.items():
            self.__dict__[key] = value
        # 打印当前配置到日志文件
        logging.info(" ### 将当前配置打印到日志文件中 ")
        for key, value in self.__dict__.items():
            logging.info(f"### {key} = {value}")


# 训练
def train(config):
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
    model_save_path = os.path.join(config.model_save_dir, 'similarity_model.pt')
    if os.path.exists(model_save_path):
        loaded_paras = torch.load(model_save_path)
        model.load_state_dict(loaded_paras)
        logging.info("## 成功载入已有模型，进行追加训练......")
    model = model.to(config.device)
    # 精细调整优化器参数，增强正则化效果
    # 为不同层设置不同的学习率和权重衰减
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': 0.01},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=5e-07, eps=1e-8)
    # 增加梯度裁剪的严格程度
    max_grad_norm = 0.5
    # 添加学习率调度器
    # lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    model.train()
    # 启用CUDA调试模式
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    bert_tokenize = BertTokenizer.from_pretrained(config.pretrained_model_dir).tokenize
    data_loader = LoadPairSentenceClassificationDataset(
        vocab_path=config.vocab_path,
        tokenizer=bert_tokenize,
        batch_size=config.batch_size,
        max_sen_len=config.max_sen_len,
        split_sep=config.split_sep,
        max_position_embeddings=config.max_position_embeddings,
        pad_index=config.pad_token_id)

    # 调试信息：检查设备是否可用
    logging.info(f"使用设备: {config.device}")
    logging.info(f"CUDA是否可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logging.info(f"GPU数量: {torch.cuda.device_count()}")
        logging.info(f"当前GPU名称: {torch.cuda.get_device_name(0)}")
    train_iter, test_iter, val_iter = \
        data_loader.load_train_val_test_data(config.train_file_path,
                                             config.val_file_path,
                                             config.test_file_path)
    lr_scheduler = get_scheduler(name='linear',
                                 optimizer=optimizer,
                                 num_warmup_steps=int(len(train_iter) * 0),
                                 num_training_steps=int(config.epochs * len(train_iter)))

    best_loss = float('inf')
    for epoch in range(config.epochs):
        losses = 0
        start_time = time.time()
        for idx, (sample, seg, label) in enumerate(train_iter):
            sample = sample.to(config.device)  # [src_len, batch_size]
            label = label.to(config.device).float()  # 相似度任务中标签通常是浮点数
            seg = seg.to(config.device)
            padding_mask = (sample == data_loader.PAD_IDX).transpose(0, 1)
            # 从数据加载器获取的是拼接后的句子对，需要拆分为两个独立句子
            # 找到第一个[SEP]标记的位置来分割句子1和句子2
            # 使用预定义的SEP标记ID (通常为102)，如果config中有定义则使用config中的值
            sep_token_id = getattr(config, 'sep_token_id', 102)
            sep_indices = (sample == sep_token_id).nonzero(as_tuple=True)
            if len(sep_indices[0]) > 0:
                # 取第一个[SEP]的位置作为分割点
                sep_pos = sep_indices[1][0].item()
                input_ids1 = sample[:sep_pos + 1, :]  # 包含[CLS]和第一个[SEP]
                input_ids2 = sample[sep_pos + 1:, :]  # 包含第二个句子
            else:
                # 如果没有找到[SEP]，则平均分割
                sep_pos = sample.size(0) // 2
                input_ids1 = sample[:sep_pos, :]
                input_ids2 = sample[sep_pos:, :]

            # 创建注意力掩码，形状保持为[batch_size, seq_len]
            attention_mask1 = (input_ids1 != data_loader.PAD_IDX).transpose(0, 1)
            attention_mask2 = (input_ids2 != data_loader.PAD_IDX).transpose(0, 1)

            # 转移到设备
            # 确保input_ids为长整型，attention_mask为布尔型
            input_ids1 = input_ids1.to(config.device, dtype=torch.long)
            input_ids2 = input_ids2.to(config.device, dtype=torch.long)
            attention_mask1 = attention_mask1.to(config.device, dtype=torch.bool)
            attention_mask2 = attention_mask2.to(config.device, dtype=torch.bool)

            # 调用模型获取预测值
            # 调试信息：检查输入张量是否有效
            # input_ids为长整型，不应包含NaN或无穷值，但我们仍进行检查
            if torch.isnan(input_ids1.float()).any() or torch.isinf(input_ids1.float()).any():
                logging.error("input_ids1 包含NaN或无穷值")
            if torch.isnan(input_ids2.float()).any() or torch.isinf(input_ids2.float()).any():
                logging.error("input_ids2 包含NaN或无穷值")
            # 检查attention_mask是否为布尔型
            if attention_mask1.dtype != torch.bool:
                logging.warning("attention_mask1 不是布尔型，可能导致类型不匹配")
            if attention_mask2.dtype != torch.bool:
                logging.warning("attention_mask2 不是布尔型，可能导致类型不匹配")

            # 调试信息：打印张量形状
            logging.debug(f"input_ids1形状: {input_ids1.shape}")
            logging.debug(f"input_ids2形状: {input_ids2.shape}")
            logging.debug(f"attention_mask1形状: {attention_mask1.shape}")
            logging.debug(f"attention_mask2形状: {attention_mask2.shape}")

            try:
                logits = model(
                    input_ids1=input_ids1,
                    input_ids2=input_ids2
                )
                # 检查输入是否有效
                if torch.isnan(input_ids1).any() or torch.isinf(input_ids1).any() or torch.isnan(input_ids2).any() or torch.isinf(input_ids2).any():
                    logging.error("输入包含NaN或无穷值")
                # 检查输出是否有效
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    logging.error("模型输出包含NaN或无穷值")
                    # 替换NaN/无穷值为0
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=1.0, neginf=0.0)
            except Exception as e:
                logging.error(f"模型前向传播出错: {str(e)}")
                raise
            # 计算二元交叉熵损失
            loss_fn = torch.nn.BCELoss()
            loss = loss_fn(logits.squeeze(), label)
            optimizer.zero_grad()
            loss.backward()
            # 应用更严格的梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            losses += loss.item()
            if idx % 10 == 0:
                logging.info(f"Epoch: {epoch}, Batch[{idx}/{len(train_iter)}], "
                             f"Train loss :{loss.item():.3f}")
        end_time = time.time()
        train_loss = losses / len(train_iter)
        logging.info(f"Epoch: {epoch}, Train loss: "
                     f"{train_loss:.3f}, Epoch time = {(end_time - start_time):.3f}s")
        if (epoch + 1) % config.model_val_per_epoch == 0:
            val_loss = evaluate(val_iter, model, config.device, data_loader.PAD_IDX, config)
            logging.info(f"Loss on val {val_loss:.3f}")
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(model.state_dict(), model_save_path)


def inference(config):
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
    model_save_path = os.path.join(config.model_save_dir, 'similarity_model.pt')
    if os.path.exists(model_save_path):
        loaded_paras = torch.load(model_save_path)
        model.load_state_dict(loaded_paras)
        logging.info("## 成功载入已有模型，进行预测......")
    model = model.to(config.device)

    # 启用CUDA调试模式
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # 调试信息：检查设备是否可用
    logging.info(f"使用设备: {config.device}")
    logging.info(f"CUDA是否可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logging.info(f"GPU数量: {torch.cuda.device_count()}")
        logging.info(f"当前GPU名称: {torch.cuda.get_device_name(0)}")

    data_loader = LoadPairSentenceClassificationDataset(vocab_path=config.vocab_path,
                                                        tokenizer=BertTokenizer.from_pretrained(
                                                            config.pretrained_model_dir).tokenize,
                                                        batch_size=config.batch_size,
                                                        max_sen_len=config.max_sen_len,
                                                        split_sep=config.split_sep,
                                                        max_position_embeddings=config.max_position_embeddings,
                                                        pad_index=config.pad_token_id,
                                                        is_sample_shuffle=config.is_sample_shuffle)
    test_iter = data_loader.load_train_val_test_data(test_file_path=config.test_file_path,
                                                     only_test=True)
    test_loss = evaluate(test_iter, model, device=config.device, PAD_IDX=data_loader.PAD_IDX, config=config)
    logging.info(f"Loss on test:{test_loss:.3f}")


def evaluate(data_iter, model, device, PAD_IDX, config):
    model.eval()
    with torch.no_grad():
        loss_sum, n = 0.0, 0
        for x, seg, y in data_iter:
            x, seg, y = x.to(device), seg.to(device), y.to(device).float()
            padding_mask = (x == PAD_IDX).transpose(0, 1)
            # 从数据加载器获取的是拼接后的句子对，需要拆分为两个独立句子
            # 找到第一个[SEP]标记的位置来分割句子1和句子2
            # 使用预定义的SEP标记ID (通常为102)，如果config中有定义则使用config中的值
            sep_token_id = getattr(config, 'sep_token_id', 102)
            sep_indices = (x == sep_token_id).nonzero(as_tuple=True)
            if len(sep_indices[0]) > 0:
                # 取第一个[SEP]的位置作为分割点
                sep_pos = sep_indices[1][0].item()
                input_ids1 = x[:sep_pos + 1, :]  # 包含[CLS]和第一个[SEP]
                input_ids2 = x[sep_pos + 1:, :]  # 包含第二个句子
            else:
                # 如果没有找到[SEP]，则平均分割（这种情况不应该发生）
                sep_pos = x.size(0) // 2
                input_ids1 = x[:sep_pos, :]
                input_ids2 = x[sep_pos:, :]

            # 创建注意力掩码，形状保持为[batch_size, seq_len]
            attention_mask1 = (input_ids1 != PAD_IDX).transpose(0, 1)
            attention_mask2 = (input_ids2 != PAD_IDX).transpose(0, 1)

            # 转移到设备
            input_ids1 = input_ids1.to(device)
            input_ids2 = input_ids2.to(device)
            attention_mask1 = attention_mask1.to(device)
            attention_mask2 = attention_mask2.to(device)

            # 调用模型获取预测值
            # 调试信息：检查输入张量是否有效
            # input_ids为长整型，不应包含NaN或无穷值，但我们仍进行检查
            if torch.isnan(input_ids1.float()).any() or torch.isinf(input_ids1.float()).any():
                logging.error("input_ids1 包含NaN或无穷值")
            if torch.isnan(input_ids2.float()).any() or torch.isinf(input_ids2.float()).any():
                logging.error("input_ids2 包含NaN或无穷值")
            # 检查attention_mask是否为布尔型
            if attention_mask1.dtype != torch.bool:
                logging.warning("attention_mask1 不是布尔型，可能导致类型不匹配")
            if attention_mask2.dtype != torch.bool:
                logging.warning("attention_mask2 不是布尔型，可能导致类型不匹配")

            # 调试信息：打印张量形状
            logging.debug(f"input_ids1形状: {input_ids1.shape}")
            logging.debug(f"input_ids2形状: {input_ids2.shape}")
            logging.debug(f"attention_mask1形状: {attention_mask1.shape}")
            logging.debug(f"attention_mask2形状: {attention_mask2.shape}")

            try:
                logits = model(
                    input_ids1=input_ids1,
                    input_ids2=input_ids2,
                    attention_mask1=attention_mask1,
                    attention_mask2=attention_mask2
                )
                # 检查输入是否有效
                if torch.isnan(input_ids1).any() or torch.isinf(input_ids1).any() or \
                        torch.isnan(input_ids2).any() or torch.isinf(input_ids2).any():
                    logging.error("输入包含NaN或无穷值")
                # 检查输出是否有效
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    logging.error("模型输出包含NaN或无穷值")
                    # 替换NaN/无穷值为0
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=1.0, neginf=0.0)
            except Exception as e:
                logging.error(f"模型前向传播出错: {str(e)}")
                raise
            # 计算二元交叉熵损失
            loss_fn = torch.nn.BCELoss()
            loss = loss_fn(logits.squeeze(), y)
            loss_sum += loss.item() * len(y)
            n += len(y)
        model.train()
        return loss_sum / n


if __name__ == '__main__':
    model_config = ModelConfig()
    train(model_config)
    inference(model_config)