from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from transformers import DataCollatorWithPadding, pipeline
# 注意要挂梯子，否则要用本地模型
from datasets import load_dataset, Dataset
import evaluate
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np
import time
import os
import glob
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)



############################训练参数配置开始#########################

class TrainingConfig:
    """训练配置类"""
    def __init__(self, 
                 learning_rate=2e-5,
                 per_device_train_batch_size=16,
                 per_device_eval_batch_size=16,
                 num_train_epochs=2,
                 weight_decay=0.01,
                 warmup_steps=0,
                 save_strategy="epoch",
                 evaluation_strategy="epoch",
                 eval_steps=500,              # 添加这个参数
                 logging_steps=500,
                 seed=42,
                 train_samples=25000,
                 test_samples=25000):
        
        self.learning_rate = learning_rate
        self.per_device_train_batch_size = per_device_train_batch_size
        self.per_device_eval_batch_size = per_device_eval_batch_size
        self.num_train_epochs = num_train_epochs
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.save_strategy = save_strategy
        self.evaluation_strategy = evaluation_strategy
        self.eval_steps = eval_steps          # 添加这个属性
        self.logging_steps = logging_steps
        self.seed = seed
        self.train_samples = train_samples
        self.test_samples = test_samples

class LoRAConfig:
    """LoRA配置类"""
    def __init__(self,
                 rank=8,
                 alpha=16,
                 dropout=0.05,
                 query=True,
                 key=False,
                 value=True,
                 projection=False,
                 mlp=False,
                 head=False):
        
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.query = query
        self.key = key
        self.value = value
        self.projection = projection
        self.mlp = mlp
        self.head = head

# 默认配置
DEFAULT_TRAINING_CONFIG = TrainingConfig()
DEFAULT_LORA_CONFIG = LoRAConfig()

############################训练参数配置结束#########################



###########################dataset加载开始##########################
def load_imdb_dataset():
    """智能加载IMDb数据集：优先在线下载，失败则使用本地数据"""
    try:
        print("尝试从Hugging Face下载IMDb数据集...")
        imdb = load_dataset("imdb")
        print("成功加载在线IMDb数据集")
        return imdb, "online"
    
    except Exception as e:
        print(f"在线下载失败: {e}")
        print("尝试使用本地aclImdb数据集...")
        
        # 使用本地数据集
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(script_dir, "aclImdb")
        
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"本地数据集目录不存在: {data_dir}")
        
        # 加载本地数据集
        local_imdb = load_local_imdb(data_dir)
        print("成功加载本地IMDb数据集")
        return local_imdb, "local"


def load_local_imdb(data_dir):
    """从本地aclImdb目录加载数据"""
    print(f"从本地目录加载数据: {data_dir}")
    
    def read_imdb_split(split_dir):
        """读取单个分割的数据"""
        texts = []
        labels = []
        
        # 读取正面评论
        pos_dir = os.path.join(split_dir, "pos")
        if os.path.exists(pos_dir):
            pos_files = glob.glob(os.path.join(pos_dir, "*.txt"))
            for file_path in pos_files:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                        if text:
                            texts.append(text)
                            labels.append(1)
                except:
                    continue
        
        # 读取负面评论
        neg_dir = os.path.join(split_dir, "neg")
        if os.path.exists(neg_dir):
            neg_files = glob.glob(os.path.join(neg_dir, "*.txt"))
            for file_path in neg_files:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                        if text:
                            texts.append(text)
                            labels.append(0)
                except:
                    continue
        
        return texts, labels
    
    # 加载训练集
    train_dir = os.path.join(data_dir, "train")
    train_texts, train_labels = read_imdb_split(train_dir)
    
    # 加载测试集
    test_dir = os.path.join(data_dir, "test")
    test_texts, test_labels = read_imdb_split(test_dir)
    
    # 创建Dataset对象
    train_dataset = Dataset.from_dict({
        'text': train_texts,
        'label': train_labels
    })
    
    test_dataset = Dataset.from_dict({
        'text': test_texts,
        'label': test_labels
    })
    
    return {
        'train': train_dataset,
        'test': test_dataset
    }


# 智能加载数据集
try:
    imdb, dataset_source = load_imdb_dataset()
    print(f"数据集来源: {dataset_source}")
    print(f"训练集大小: {len(imdb['train'])}")
    print(f"测试集大小: {len(imdb['test'])}")
    
except Exception as e:
    print(f"无法加载数据集: {e}")
    exit(1)

##########################dataset加载结束##########################



##################################模型定义开始#########################
# 检查GPU是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 初始化tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

class LoRALayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = torch.nn.Parameter(torch.randn(in_dim, rank) * std_dev)
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x):
        x = self.alpha * (x @ self.A @ self.B)
        return x
    
    
class LinearWithLoRA(torch.nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)


class LinearWithDoRA(nn.Module):
    """DoRA线性层"""
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )
        self.m = nn.Parameter(
            self.linear.weight.norm(p=2, dim=0, keepdim=True))

    def forward(self, x):
        lora = self.lora.A @ self.lora.B
        numerator = self.linear.weight + self.lora.alpha * lora.T
        denominator = numerator.norm(p=2, dim=0, keepdim=True)
        directional_component = numerator / denominator
        new_weight = self.m * directional_component
        return F.linear(x, new_weight, self.linear.bias)

############################模型定义结束#########################






######################################tokenize和metrics计算开始#########################

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True)

def compute_metrics(eval_pred):
    """计算评估指标 - 自动检测evaluate库并降级处理"""
    import numpy as np
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    try:
        accuracy_metric = evaluate.load("accuracy")
        precision_metric = evaluate.load("precision")
        recall_metric = evaluate.load("recall")
        f1_metric = evaluate.load("f1")

        accuracy = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]
        precision = precision_metric.compute(predictions=predictions, references=labels)["precision"]
        recall = recall_metric.compute(predictions=predictions, references=labels)["recall"]
        f1 = f1_metric.compute(predictions=predictions, references=labels)["f1"]

        return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}
        
    except Exception as e:
        print(f"注意: evaluate库不可用 ({str(e)[:50]}...)，使用手动计算")
        
        # 计算准确率
        accuracy = np.mean(predictions == labels)
        
        # 计算混淆矩阵指标
        tp = np.sum((predictions == 1) & (labels == 1))
        tn = np.sum((predictions == 0) & (labels == 0))
        fp = np.sum((predictions == 1) & (labels == 0))
        fn = np.sum((predictions == 0) & (labels == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "accuracy": float(accuracy),
            "precision": float(precision), 
            "recall": float(recall),
            "f1": float(f1)
        }
    
def convert_to_number(label):
    if label == 'Negative' or label == 'NEGATIVE':
        return 0
    elif label == 'Positive' or label == 'POSITIVE':
        return 1
    else:
        raise ValueError(f"wrong label: {label}")

#######################################tokenize和metrics计算结束#########################


########################################预训练模型测试开始#########################
def test_pretrain_accuracy(test_samples=25000):
    """测试预训练模型准确率"""
    test_dataset = imdb["test"].shuffle(seed=42).select([i for i in list(range(test_samples))])
    
    # 加载预训练模型
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    model.to(device)
    
    class_labels = ['Negative', 'Positive']
    model.config.id2label = {0: class_labels[0], 1: class_labels[1]}
    device_id = 0 if device.type == 'cuda' else -1
    sentiment_model = pipeline(task='sentiment-analysis', model=model, tokenizer=tokenizer, device=device_id)
    
    n_correct = 0
    for i in range(len(test_dataset)):
        label = test_dataset[i]['label']
        text = test_dataset[i]['text']
        if len(text) > 512:
            text = text[0:512]
        result = sentiment_model(text)
        result = convert_to_number(result[0]['label'])
        if result == int(label):
            n_correct += 1
    
    accuracy = n_correct * 1.0 / len(test_dataset)
    print('*****pretrained model*****')
    print(f"正确: {n_correct}, 总数: {len(test_dataset)}, 准确率: {accuracy:.4f}")
    return accuracy
#########################################预训练模型测试结束#########################

#######################################全finetune训练开始#########################

def train_full_finetune(training_config=None, return_history=False):
    """训练完整微调模型，可选择返回训练历史"""
    if training_config is None:
        training_config = DEFAULT_TRAINING_CONFIG
    
    print(f"开始训练完整微调模型...")
    print(f"训练配置: lr={training_config.learning_rate}, epochs={training_config.num_train_epochs}")
    
    # 准备数据
    train_dataset = imdb["train"].shuffle(seed=training_config.seed).select([i for i in list(range(training_config.train_samples))])
    test_dataset = imdb["test"].shuffle(seed=training_config.seed).select([i for i in list(range(training_config.test_samples))])

    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 创建模型
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

    # 训练参数
    output_dir_name = "4000-imdb"
    training_args = TrainingArguments(
        output_dir=output_dir_name,
        learning_rate=training_config.learning_rate,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        num_train_epochs=training_config.num_train_epochs,
        weight_decay=training_config.weight_decay,
        warmup_steps=training_config.warmup_steps,
        save_strategy=training_config.save_strategy,
        evaluation_strategy=training_config.evaluation_strategy,
        eval_steps=getattr(training_config, 'eval_steps', 500),
        logging_steps=training_config.logging_steps,
        seed=training_config.seed,
        push_to_hub=False,
    )

    # 训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    train_output = trainer.train()
    
    # 保存模型
    os.makedirs("4000-imdb", exist_ok=True)
    path = "4000-imdb/final"
    torch.save(model, path)
    print("完整微调模型训练完成")
    
    if return_history:
        # 提取训练历史
        history = {
            'train_loss': [],
            'eval_loss': [],
            'eval_accuracy': []
        }
        
        print(f"提取训练历史，总共{len(trainer.state.log_history)}条记录")
        for i, log in enumerate(trainer.state.log_history):
            print(f"记录{i}: {log}")
            
            if 'loss' in log and 'eval_loss' not in log:  # 训练损失字段是'loss'
                history['train_loss'].append(log['loss'])
            if 'eval_loss' in log:
                history['eval_loss'].append(log['eval_loss'])
            if 'eval_accuracy' in log:
                history['eval_accuracy'].append(log['eval_accuracy'])
        
        print(f"最终提取结果:")
        print(f"  训练损失点数: {len(history['train_loss'])}")
        print(f"  验证损失点数: {len(history['eval_loss'])}")
        print(f"  验证准确率点数: {len(history['eval_accuracy'])}")
        
        return model, history
    else:
        return model

def test_full_finetune_accuracy(test_samples=25000):
    """测试完整微调模型准确率"""
    test_dataset = imdb["test"].shuffle(seed=42).select([i for i in list(range(test_samples))])

    path = "4000-imdb/final"
    model = torch.load(path, map_location=device)
    model.to(device)
    class_labels = ['Negative', 'Positive']
    model.config.id2label = {0: class_labels[0], 1: class_labels[1]}
    device_id = 0 if device.type == 'cuda' else -1
    sentiment_model = pipeline(task='sentiment-analysis', model=model, tokenizer=tokenizer, device=device_id)
    
    n_correct = 0
    for i in range(len(test_dataset)):
        label = test_dataset[i]['label']
        text = test_dataset[i]['text']
        if len(text) > 512:
            text = text[0:512]
        result = sentiment_model(text)
        result = convert_to_number(result[0]['label'])
        if result == int(label):
            n_correct += 1
    
    accuracy = n_correct * 1.0 / len(test_dataset)
    print('*****full finetune*****')
    print(f"正确: {n_correct}, 总数: {len(test_dataset)}, 准确率: {accuracy:.4f}")
    return accuracy

#########################################全finetune训练结束#########################

#######################################LoRA训练开始#########################

def train_lora(training_config=None, lora_config=None, return_history=False):
    """训练LoRA模型，可选择返回训练历史"""
    if training_config is None:
        training_config = DEFAULT_TRAINING_CONFIG
    if lora_config is None:
        lora_config = DEFAULT_LORA_CONFIG
    
    print(f"开始训练LoRA模型...")
    print(f"训练配置: lr={training_config.learning_rate}, epochs={training_config.num_train_epochs}")
    print(f"LoRA配置: rank={lora_config.rank}, alpha={lora_config.alpha}")
    
    # 创建模型并冻结参数
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    for param in model.parameters():
        param.requires_grad = False
    
    # 应用LoRA
    assign_lora = partial(LinearWithLoRA, rank=lora_config.rank, alpha=lora_config.alpha)

    for layer in model.distilbert.transformer.layer:
        if lora_config.query:
            layer.attention.q_lin = assign_lora(layer.attention.q_lin)
        if lora_config.key:
            layer.attention.k_lin = assign_lora(layer.attention.k_lin)
        if lora_config.value:
            layer.attention.v_lin = assign_lora(layer.attention.v_lin)
        if lora_config.projection:
            layer.attention.out_lin = assign_lora(layer.attention.out_lin)
        if lora_config.mlp:
            layer.ffn.lin1 = assign_lora(layer.ffn.lin1)
            layer.ffn.lin2 = assign_lora(layer.ffn.lin2)
    if lora_config.head:
        model.pre_classifier = assign_lora(model.pre_classifier)
        model.classifier = assign_lora(model.classifier)

    # 确保LoRA参数可训练
    for name, param in model.named_parameters():
        if 'lora' in name:
            param.requires_grad = True

    # 准备数据
    train_dataset = imdb["train"].shuffle(seed=training_config.seed).select([i for i in list(range(training_config.train_samples))])
    test_dataset = imdb["test"].shuffle(seed=training_config.seed).select([i for i in list(range(training_config.test_samples))])

    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 训练参数
    output_dir_name = "4000-imdb-lora"
    training_args = TrainingArguments(
        output_dir=output_dir_name,
        learning_rate=training_config.learning_rate,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        num_train_epochs=training_config.num_train_epochs,
        weight_decay=training_config.weight_decay,
        warmup_steps=training_config.warmup_steps,
        save_strategy=training_config.save_strategy,
        evaluation_strategy=training_config.evaluation_strategy,
        eval_steps=getattr(training_config, 'eval_steps', 500),
        logging_steps=training_config.logging_steps,
        seed=training_config.seed,
        push_to_hub=False,
    )

    # 训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    train_output = trainer.train()
    
    # 保存模型
    os.makedirs("4000-imdb-lora", exist_ok=True)
    path = "4000-imdb-lora/final"
    torch.save(model, path)
    print("LoRA模型训练完成")
    
    if return_history:
        # 改进的训练历史提取
        history = {
            'train_loss': [],
            'eval_loss': [],
            'eval_accuracy': []
        }
        
        print(f"提取训练历史，总共{len(trainer.state.log_history)}条记录")
        for i, log in enumerate(trainer.state.log_history):
            print(f"记录{i}: {log}")
            
            if 'loss' in log and 'eval_loss' not in log:  # 训练损失字段是'loss'
                history['train_loss'].append(log['loss'])
            if 'eval_loss' in log:
                history['eval_loss'].append(log['eval_loss'])
            if 'eval_accuracy' in log:
                history['eval_accuracy'].append(log['eval_accuracy'])
        
        print(f"最终提取结果:")
        print(f"  训练损失点数: {len(history['train_loss'])}")
        print(f"  验证损失点数: {len(history['eval_loss'])}")
        print(f"  验证准确率点数: {len(history['eval_accuracy'])}")
        
        return model, history
    else:
        return model

def test_lora_accuracy(test_samples=25000):
    """测试LoRA模型准确率"""
    test_dataset = imdb["test"].shuffle(seed=42).select([i for i in list(range(test_samples))])

    path = "4000-imdb-lora/final"
    model = torch.load(path, map_location=device)
    model.to(device)
    class_labels = ['Negative', 'Positive']
    model.config.id2label = {0: class_labels[0], 1: class_labels[1]}
    device_id = 0 if device.type == 'cuda' else -1
    sentiment_model = pipeline(task='sentiment-analysis', model=model, tokenizer=tokenizer, device=device_id)
    
    n_correct = 0
    for i in range(len(test_dataset)):
        label = test_dataset[i]['label']
        text = test_dataset[i]['text']
        if len(text) > 512:
            text = text[0:512]
        result = sentiment_model(text)
        result = convert_to_number(result[0]['label'])
        if result == int(label):
            n_correct += 1
    
    accuracy = n_correct * 1.0 / len(test_dataset)
    print('*****lora*****')
    print(f"正确: {n_correct}, 总数: {len(test_dataset)}, 准确率: {accuracy:.4f}")
    return accuracy

########################################LoRA训练结束#########################

#######################################DoRA训练开始#########################

def train_dora(training_config=None, lora_config=None, return_history=False):
    """训练DoRA模型，可选择返回训练历史"""
    if training_config is None:
        training_config = DEFAULT_TRAINING_CONFIG
    if lora_config is None:
        lora_config = DEFAULT_LORA_CONFIG
    
    print(f"开始训练DoRA模型...")
    print(f"训练配置: lr={training_config.learning_rate}, epochs={training_config.num_train_epochs}")
    print(f"DoRA配置: rank={lora_config.rank}, alpha={lora_config.alpha}")
    
    # 创建模型并冻结参数
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
    for param in model.parameters():
        param.requires_grad = False
    
    # 应用DoRA
    assign_dora = partial(LinearWithDoRA, rank=lora_config.rank, alpha=lora_config.alpha)

    for layer in model.distilbert.transformer.layer:
        if lora_config.query:
            layer.attention.q_lin = assign_dora(layer.attention.q_lin)
        if lora_config.key:
            layer.attention.k_lin = assign_dora(layer.attention.k_lin)
        if lora_config.value:
            layer.attention.v_lin = assign_dora(layer.attention.v_lin)
        if lora_config.projection:
            layer.attention.out_lin = assign_dora(layer.attention.out_lin)
        if lora_config.mlp:
            layer.ffn.lin1 = assign_dora(layer.ffn.lin1)
            layer.ffn.lin2 = assign_dora(layer.ffn.lin2)
    if lora_config.head:
        model.pre_classifier = assign_dora(model.pre_classifier)
        model.classifier = assign_dora(model.classifier)

    # 修改：精确匹配DoRA参数
    print("DoRA参数统计:")
    dora_param_count = 0
    for name, param in model.named_parameters():
        # 只激活真正的DoRA参数：LoRA的A和B矩阵，以及DoRA的m参数
        if ('lora.A' in name or 'lora.B' in name or 
            (name.endswith('.m') and any(layer_name in name for layer_name in 
                ['q_lin', 'k_lin', 'v_lin', 'out_lin', 'lin1', 'lin2', 'pre_classifier', 'classifier']))):
            param.requires_grad = True
            dora_param_count += param.numel()
            print(f"  {name}: {param.shape} -> {param.numel():,} 参数")
        else:
            param.requires_grad = False
    
    print(f"DoRA总可训练参数: {dora_param_count:,}")

    # 准备数据
    train_dataset = imdb["train"].shuffle(seed=training_config.seed).select([i for i in list(range(training_config.train_samples))])
    test_dataset = imdb["test"].shuffle(seed=training_config.seed).select([i for i in list(range(training_config.test_samples))])

    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 训练参数
    output_dir_name = "4000-imdb-dora"
    training_args = TrainingArguments(
        output_dir=output_dir_name,
        learning_rate=training_config.learning_rate,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        per_device_eval_batch_size=training_config.per_device_eval_batch_size,
        num_train_epochs=training_config.num_train_epochs,
        weight_decay=training_config.weight_decay,
        warmup_steps=training_config.warmup_steps,
        save_strategy=training_config.save_strategy,
        evaluation_strategy=training_config.evaluation_strategy,
        eval_steps=getattr(training_config, 'eval_steps', 500),
        logging_steps=training_config.logging_steps,
        seed=training_config.seed,
        push_to_hub=False,
    )

    # 训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    train_output = trainer.train()
    
    # 保存模型
    os.makedirs("4000-imdb-dora", exist_ok=True)
    path = "4000-imdb-dora/final"
    torch.save(model, path)
    print("DoRA模型训练完成")
    
    if return_history:
        # 提取训练历史
        history = {
            'train_loss': [],
            'eval_loss': [],
            'eval_accuracy': []
        }
        
        print(f"提取训练历史，总共{len(trainer.state.log_history)}条记录")
        for i, log in enumerate(trainer.state.log_history):
            print(f"记录{i}: {log}")
            
            if 'loss' in log and 'eval_loss' not in log:  # 训练损失字段是'loss'
                history['train_loss'].append(log['loss'])
            if 'eval_loss' in log:
                history['eval_loss'].append(log['eval_loss'])
            if 'eval_accuracy' in log:
                history['eval_accuracy'].append(log['eval_accuracy'])
        
        print(f"最终提取结果:")
        print(f"  训练损失点数: {len(history['train_loss'])}")
        print(f"  验证损失点数: {len(history['eval_loss'])}")
        print(f"  验证准确率点数: {len(history['eval_accuracy'])}")
        
        return model, history
    else:
        return model

def test_dora_accuracy(test_samples=25000):
    """测试DoRA模型准确率"""
    test_dataset = imdb["test"].shuffle(seed=42).select([i for i in list(range(test_samples))])

    path = "4000-imdb-dora/final"
    model = torch.load(path, map_location=device)
    model.to(device)
    class_labels = ['Negative', 'Positive']
    model.config.id2label = {0: class_labels[0], 1: class_labels[1]}
    device_id = 0 if device.type == 'cuda' else -1
    sentiment_model = pipeline(task='sentiment-analysis', model=model, tokenizer=tokenizer, device=device_id)
    
    n_correct = 0
    for i in range(len(test_dataset)):
        label = test_dataset[i]['label']
        text = test_dataset[i]['text']
        if len(text) > 512:
            text = text[0:512]
        result = sentiment_model(text)
        result = convert_to_number(result[0]['label'])
        if result == int(label):
            n_correct += 1
    
    accuracy = n_correct * 1.0 / len(test_dataset)
    print('*****dora*****')
    print(f"正确: {n_correct}, 总数: {len(test_dataset)}, 准确率: {accuracy:.4f}")
    return accuracy

#######################################DoRA训练结束#########################


#######################################实验函数开始#########################

def experiment_compare_models(training_config=None, lora_config=None, include_full_finetune=True, include_pretrained=True):
    """
    实验1：比较不同模型的性能
    """
    print("=" * 80)
    print("实验1：比较不同模型性能")
    print("=" * 80)
    
    # 使用传入的配置或默认配置
    if training_config is None:
        training_config = TrainingConfig(
            learning_rate=2e-5,
            num_train_epochs=2,
            train_samples=5000,
            test_samples=1000,
            per_device_train_batch_size=16,
            evaluation_strategy="steps",
            eval_steps=50,
            logging_steps=50,
        )
    
    if lora_config is None:
        lora_config = LoRAConfig(rank=8, alpha=16)
    
    print(f"实验配置:")
    print(f"  学习率: {training_config.learning_rate}")
    print(f"  训练轮数: {training_config.num_train_epochs}")
    print(f"  训练样本: {training_config.train_samples}")
    print(f"  测试样本: {training_config.test_samples}")
    print(f"  LoRA rank: {lora_config.rank}, alpha: {lora_config.alpha}")
    print(f"  包含预训练模型: {include_pretrained}")
    print(f"  包含完整微调: {include_full_finetune}")
    
    results = {}
    
    # 0. 测试预训练模型（如果需要）
    if include_pretrained:
        print("\n0. 测试预训练模型...")
        start_time = time.time()
        
        pretrain_accuracy = test_pretrain_accuracy(training_config.test_samples)
        pretrain_test_time = time.time() - start_time
        
        # 预训练模型参数信息
        pretrain_model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
        pretrain_params = count_trainable_parameters(pretrain_model)
        
        results['Pretrained'] = {
            'accuracy': pretrain_accuracy,
            'train_time': 0,  # 预训练模型无需训练
            'test_time': pretrain_test_time,
            'trainable_params': 0,  # 没有额外的可训练参数
            'total_params': pretrain_params['total'],
            'history': {
                'train_loss': [],
                'eval_loss': [],
                'eval_accuracy': []
            }
        }
    
    # 1. 训练LoRA模型
    print("\n1. 训练LoRA模型...")
    start_time = time.time()
    
    lora_model, lora_history = train_lora(training_config, lora_config, return_history=True)
    lora_train_time = time.time() - start_time
    
    # 测试LoRA
    lora_accuracy = test_lora_accuracy(training_config.test_samples)
    lora_params = count_trainable_parameters(lora_model)
    
    results['LoRA'] = {
        'accuracy': lora_accuracy,
        'train_time': lora_train_time,
        'trainable_params': lora_params['trainable'],
        'total_params': lora_params['total'],
        'history': lora_history
    }
    
    # 2. 训练DoRA模型
    print("\n2. 训练DoRA模型...")
    start_time = time.time()
    
    dora_model, dora_history = train_dora(training_config, lora_config, return_history=True)
    dora_train_time = time.time() - start_time
    
    # 测试DoRA
    dora_accuracy = test_dora_accuracy(training_config.test_samples)
    dora_params = count_trainable_parameters(dora_model)
    
    results['DoRA'] = {
        'accuracy': dora_accuracy,
        'train_time': dora_train_time,
        'trainable_params': dora_params['trainable'],
        'total_params': dora_params['total'],
        'history': dora_history
    }
    
    # 3. 训练完整微调模型
    if include_full_finetune:
        print("\n3. 训练完整微调模型...")
        start_time = time.time()
        
        full_model, full_history = train_full_finetune(training_config, return_history=True)
        full_train_time = time.time() - start_time
        
        # 测试完整微调
        full_accuracy = test_full_finetune_accuracy(training_config.test_samples)
        full_params = count_trainable_parameters(full_model)
        
        results['Full Finetune'] = {
            'accuracy': full_accuracy,
            'train_time': full_train_time,
            'trainable_params': full_params['trainable'],
            'total_params': full_params['total'],
            'history': full_history
        }
    
    # 打印结果总结
    print("\n" + "="*80)
    print("实验结果总结:")
    print("="*80)
    for model_name, result in results.items():
        print(f"{model_name}:")
        print(f"  准确率: {result['accuracy']:.4f}")
        print(f"  训练时间: {result['train_time']:.1f}秒")
        print(f"  可训练参数: {result['trainable_params']:,}")
        if result['trainable_params'] > 0:
            print(f"  参数效率: {result['accuracy']/result['trainable_params']*1000000:.4f} (准确率/百万参数)")
        print()
    
    # 保存结果
    import json
    filename = f'model_comparison_results_rank{lora_config.rank}.json'
    with open(filename, 'w') as f:
        serializable_results = {}
        for model_name, result in results.items():
            serializable_results[model_name] = {
                'accuracy': result['accuracy'],
                'train_time': result['train_time'],
                'trainable_params': result['trainable_params'],
                'total_params': result['total_params'],
                'history': {
                    'train_loss': result['history']['train_loss'],
                    'eval_loss': result['history']['eval_loss'],
                    'eval_accuracy': result['history']['eval_accuracy']
                }
            }
        json.dump(serializable_results, f, indent=2)
    
    print(f"实验1完成！结果已保存到 {filename}")
    return results


def experiment_rank_comparison(training_config=None, ranks=None, methods=None):
    """
    实验2：比较不同rank的LoRA和DoRA性能
    
    参数:
    - training_config: 训练配置，默认使用快速配置
    - ranks: 要测试的rank列表，默认[4, 8, 16, 32]
    - methods: 要测试的方法列表，默认['LoRA', 'DoRA']
    """
    print("=" * 80)
    print("实验2：比较不同rank的LoRA和DoRA性能")
    print("=" * 80)
    
    # 使用传入的配置或默认配置
    if training_config is None:
        training_config = TrainingConfig(
            learning_rate=2e-5,
            num_train_epochs=2,
            train_samples=3000,
            test_samples=500,
            per_device_train_batch_size=16,
            evaluation_strategy="steps",
            eval_steps=30,
            logging_steps=30,
        )
    
    if ranks is None:
        ranks = [4, 8, 16, 32]
    
    if methods is None:
        methods = ['LoRA', 'DoRA']
    
    print(f"实验配置:")
    print(f"  学习率: {training_config.learning_rate}")
    print(f"  训练轮数: {training_config.num_train_epochs}")
    print(f"  训练样本: {training_config.train_samples}")
    print(f"  测试样本: {training_config.test_samples}")
    print(f"  测试ranks: {ranks}")
    print(f"  测试方法: {methods}")
    
    results = {}
    for method in methods:
        results[method] = {}
    
    for rank in ranks:
        print(f"\n测试 Rank {rank}")
        lora_config = LoRAConfig(rank=rank, alpha=rank*2)
        
        # 测试LoRA
        if 'LoRA' in methods:
            print(f"  训练LoRA (rank={rank})...")
            start_time = time.time()
            lora_model, lora_history = train_lora(training_config, lora_config, return_history=True)
            lora_train_time = time.time() - start_time
            
            lora_accuracy = test_lora_accuracy(training_config.test_samples)
            lora_params = count_trainable_parameters(lora_model)
            
            results['LoRA'][rank] = {
                'accuracy': lora_accuracy,
                'train_time': lora_train_time,
                'trainable_params': lora_params['trainable'],
                'total_params': lora_params['total'],
                'history': lora_history
            }
        
        # 测试DoRA
        if 'DoRA' in methods:
            print(f"  训练DoRA (rank={rank})...")
            start_time = time.time()
            dora_model, dora_history = train_dora(training_config, lora_config, return_history=True)
            dora_train_time = time.time() - start_time
            
            dora_accuracy = test_dora_accuracy(training_config.test_samples)
            dora_params = count_trainable_parameters(dora_model)
            
            results['DoRA'][rank] = {
                'accuracy': dora_accuracy,
                'train_time': dora_train_time,
                'trainable_params': dora_params['trainable'],
                'total_params': dora_params['total'],
                'history': dora_history
            }
    
    # 保存结果
    import json
    filename = f'rank_comparison_results_{"-".join(map(str, ranks))}.json'
    with open(filename, 'w') as f:
        serializable_results = {}
        for method in methods:
            if method in results:
                serializable_results[method] = {}
                for rank, result in results[method].items():
                    serializable_results[method][rank] = {
                        'accuracy': result['accuracy'],
                        'train_time': result['train_time'],
                        'trainable_params': result['trainable_params'],
                        'total_params': result['total_params'],
                        'history': {
                            'train_loss': result['history']['train_loss'],
                            'eval_loss': result['history']['eval_loss'],
                            'eval_accuracy': result['history']['eval_accuracy']
                        }
                    }
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n实验2完成！结果已保存到 {filename}")
    return results




def count_trainable_parameters(model):
    """计算模型的可训练参数数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n详细参数统计:")
    print(f"{'参数名':<60} {'形状':<20} {'参数数':<12} {'可训练'}")
    print("-" * 100)
    
    lora_a_params = 0
    lora_b_params = 0
    dora_m_params = 0
    other_trainable = 0
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            param_count = param.numel()
            print(f"{name:<60} {str(param.shape):<20} {param_count:<12,} {'✓'}")
            
            if 'lora.A' in name:
                lora_a_params += param_count
            elif 'lora.B' in name:
                lora_b_params += param_count
            elif name.endswith('.m'):
                dora_m_params += param_count
            else:
                other_trainable += param_count
    
    print("-" * 100)
    print(f"LoRA A矩阵参数: {lora_a_params:,}")
    print(f"LoRA B矩阵参数: {lora_b_params:,}")
    print(f"DoRA m向量参数: {dora_m_params:,}")
    print(f"其他可训练参数: {other_trainable:,}")
    print(f"总可训练参数: {trainable_params:,}")
    print(f"总参数: {total_params:,}")
    print(f"可训练比例: {100 * trainable_params / total_params:.2f}%")
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'percentage': 100 * trainable_params / total_params,
        'lora_a': lora_a_params,
        'lora_b': lora_b_params,
        'dora_m': dora_m_params,
        'other': other_trainable
    }

#######################################画图函数开始#########################

def plot_model_comparison_results(results_file='model_comparison_results.json'):
    """绘制模型比较结果 - 包含时间比较"""
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 设置matplotlib为非交互模式
    plt.ioff()
    
    # 加载结果
    with open(results_file, 'r') as f:
        results = json.load(f)

    print("\n调试：训练历史数据检查")
    print("-" * 40)
    for model_name, result in results.items():
        train_loss = result['history']['train_loss']
        eval_loss = result['history']['eval_loss']
        eval_acc = result['history']['eval_accuracy']
        print(f"{model_name}:")
        print(f"  训练损失点数: {len(train_loss)}")
        print(f"  验证损失点数: {len(eval_loss)}")
        print(f"  验证准确率点数: {len(eval_acc)}")
        if len(train_loss) > 0:
            print(f"  训练损失范围: {min(train_loss):.4f} - {max(train_loss):.4f}")
        print()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Model Performance vs Parameter Efficiency', fontsize=16, fontweight='bold')
    
    models = list(results.keys())
    # 为不同模型分配颜色
    color_map = {
        'Pretrained': '#95A5A6',
        'LoRA': '#FF6B6B', 
        'DoRA': '#4ECDC4', 
        'Full Finetune': '#45B7D1'
    }
    colors = [color_map.get(model, '#34495E') for model in models]
    
    # 1. 训练损失曲线
    ax1 = axes[0, 0]
    has_train_loss = False
    for model, color in zip(models, colors):
        train_loss = results[model]['history']['train_loss']
        if train_loss and len(train_loss) > 0:
            steps = list(range(len(train_loss)))
            ax1.plot(steps, train_loss, label=model, color=color, linewidth=2, marker='o', markersize=4)
            has_train_loss = True
            print(f"绘制 {model} 训练损失: {len(train_loss)} 个点")
    
    
    if has_train_loss:
        ax1.set_title('Training Loss Curves')
        ax1.set_xlabel('Steps')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    else:
        ax1.text(0.5, 0.5, 'No Training Loss Data\n(Increase epochs or logging frequency)', 
                ha='center', va='center', transform=ax1.transAxes, fontsize=10)
        ax1.set_title('Training Loss (No Data)')
    
    # 2. 最终准确率比较
    ax2 = axes[0, 1]
    accuracies = [results[model]['accuracy'] for model in models]
    bars = ax2.bar(models, accuracies, color=colors, alpha=0.8)
    ax2.set_title('Final Accuracy Comparison')
    ax2.set_ylabel('Accuracy')
    ax2.tick_params(axis='x', rotation=45)
    ax2.set_ylim(0, 1)
    for bar, acc in zip(bars, accuracies):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{acc:.3f}', ha='center', fontweight='bold', fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. 可训练参数数量比较（对数刻度）
    ax3 = axes[0, 2]
    trainable_params = [results[model]['trainable_params'] for model in models]
    # 处理预训练模型的0参数
    trainable_params_plot = [max(1, p) for p in trainable_params]  # 避免log(0)
    
    bars = ax3.bar(models, trainable_params_plot, color=colors, alpha=0.8)
    ax3.set_yscale('log')
    ax3.set_title('Trainable Parameters (Log Scale)')
    ax3.set_ylabel('Parameters')
    ax3.tick_params(axis='x', rotation=45)
    
    for bar, params in zip(bars, trainable_params):
        if params > 0:
            if params >= 1000000:
                label = f'{params/1000000:.1f}M'
            elif params >= 1000:
                label = f'{params/1000:.1f}K'
            else:
                label = f'{params}'
        else:
            label = '0'
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.5, 
                label, ha='center', fontweight='bold', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. 参数效率比较（准确率/参数数量）
    ax4 = axes[1, 0]
    efficiencies = []
    eff_models = []
    eff_colors = []
    
    for i, (model, color) in enumerate(zip(models, colors)):
        if results[model]['trainable_params'] > 0:  # 排除预训练模型
            eff = results[model]['accuracy'] / (results[model]['trainable_params'] / 1000000)  # 每百万参数的准确率
            efficiencies.append(eff)
            eff_models.append(model)
            eff_colors.append(color)
    
    if efficiencies:
        bars = ax4.bar(eff_models, efficiencies, color=eff_colors, alpha=0.8)
        ax4.set_title('Parameter Efficiency\n(Accuracy per Million Parameters)')
        ax4.set_ylabel('Accuracy / Million Parameters')
        ax4.tick_params(axis='x', rotation=45)
        for bar, eff in zip(bars, efficiencies):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(efficiencies)*0.02, 
                    f'{eff:.2f}', ha='center', fontweight='bold', fontsize=10)
        ax4.grid(True, alpha=0.3, axis='y')
    else:
        ax4.text(0.5, 0.5, 'No Parameter Efficiency Data', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Parameter Efficiency (No Data)')
    
    # 5. 训练时间比较
    ax5 = axes[1, 1]
    train_times = []
    time_models = []
    time_colors = []
    
    for model, color in zip(models, colors):
        if results[model]['train_time'] > 0:  # 只显示有训练时间的模型
            train_times.append(results[model]['train_time'])
            time_models.append(model)
            time_colors.append(color)
    
    if train_times:
        bars = ax5.bar(time_models, train_times, color=time_colors, alpha=0.8)
        ax5.set_title('Training Time Comparison')
        ax5.set_ylabel('Time (seconds)')
        ax5.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar, time in zip(bars, train_times):
            ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(train_times)*0.02, 
                    f'{time:.1f}s', ha='center', fontweight='bold', fontsize=10)
        ax5.grid(True, alpha=0.3, axis='y')
    else:
        ax5.text(0.5, 0.5, 'No Training Time Data', 
                ha='center', va='center', transform=ax5.transAxes, fontsize=12)
        ax5.set_title('Training Time (No Data)')
    
    # 6. 参数数量详细对比（包含总参数和可训练参数）
    ax6 = axes[1, 2]
    x = np.arange(len(models))
    width = 0.35
    
    total_params = [results[model]['total_params'] / 1000000 for model in models]  # 转换为百万
    trainable_params_m = [results[model]['trainable_params'] / 1000000 for model in models]
    
    bars1 = ax6.bar(x - width/2, total_params, width, label='Total Parameters', 
                   color='lightgray', alpha=0.7)
    bars2 = ax6.bar(x + width/2, trainable_params_m, width, label='Trainable Parameters', 
                   color=[colors[i] for i in range(len(models))], alpha=0.8)
    
    ax6.set_title('Parameter Count Comparison')
    ax6.set_ylabel('Parameters (Millions)')
    ax6.set_xticks(x)
    ax6.set_xticklabels(models, rotation=45)
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签 - 只为可训练参数添加标签
    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            ax6.text(bar.get_x() + bar.get_width()/2., height + max(trainable_params_m)*0.02,
                    f'{height:.1f}M', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('model_comparison_plots.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print("模型比较图表已保存为 model_comparison_plots.png")
    
    # 打印参数统计摘要
    print("\n参数效率摘要:")
    print("-" * 60)
    for model in models:
        acc = results[model]['accuracy']
        total = results[model]['total_params']
        trainable = results[model]['trainable_params']
        train_time = results[model]['train_time']
        
        print(f"{model}:")
        print(f"  准确率: {acc:.4f}")
        print(f"  训练时间: {train_time:.1f}秒")
        print(f"  总参数: {total:,} ({total/1000000:.1f}M)")
        print(f"  可训练参数: {trainable:,} ({trainable/1000000:.1f}M)")
        if trainable > 0:
            print(f"  可训练比例: {trainable/total*100:.2f}%")
            print(f"  参数效率: {acc/(trainable/1000000):.2f} (acc/M params)")
            print(f"  时间效率: {acc/train_time:.4f} (acc/sec)")
        print()


def plot_rank_comparison_results(results_file='rank_comparison_results.json'):
    """绘制rank比较结果"""
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 设置matplotlib为非交互模式
    plt.ioff()
    
    # 加载结果
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # 创建1x2布局的图表
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle('LoRA vs DoRA: Rank Impact Analysis', fontsize=16, fontweight='bold')
    
    ranks = [int(rank) for rank in results['LoRA'].keys()]
    ranks.sort()
    
    # 配色方案
    lora_color = '#FF6B6B'
    dora_color = '#4ECDC4'
    
    # 1. 准确率对比 
    ax1 = axes[0]
    lora_acc = [results['LoRA'][str(rank)]['accuracy'] for rank in ranks]
    dora_acc = [results['DoRA'][str(rank)]['accuracy'] for rank in ranks]
    
    ax1.plot(ranks, lora_acc, 'o-', label='LoRA', color=lora_color, linewidth=3, markersize=10)
    ax1.plot(ranks, dora_acc, 's-', label='DoRA', color=dora_color, linewidth=3, markersize=10)
    
    # 添加数值标签
    for i, (rank, lora, dora) in enumerate(zip(ranks, lora_acc, dora_acc)):
        ax1.annotate(f'{lora:.3f}', (rank, lora), textcoords="offset points", 
                    xytext=(0,12), ha='center', fontsize=10, fontweight='bold')
        ax1.annotate(f'{dora:.3f}', (rank, dora), textcoords="offset points", 
                    xytext=(0,-18), ha='center', fontsize=10, fontweight='bold')
    
    ax1.set_title('Accuracy vs Rank', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Rank', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(min(min(lora_acc), min(dora_acc)) - 0.02, 
                 max(max(lora_acc), max(dora_acc)) + 0.04)
    
    # 设置x轴刻度
    ax1.set_xticks(ranks)
    ax1.set_xticklabels(ranks)
    
    # 2. 训练时间对比
    ax2 = axes[1]
    lora_time = [results['LoRA'][str(rank)]['train_time'] for rank in ranks]
    dora_time = [results['DoRA'][str(rank)]['train_time'] for rank in ranks]
    
    ax2.plot(ranks, lora_time, 'o-', label='LoRA', color=lora_color, linewidth=3, markersize=10)
    ax2.plot(ranks, dora_time, 's-', label='DoRA', color=dora_color, linewidth=3, markersize=10)
    
    # 添加数值标签
    for i, (rank, lora, dora) in enumerate(zip(ranks, lora_time, dora_time)):
        ax2.annotate(f'{lora:.1f}s', (rank, lora), textcoords="offset points", 
                    xytext=(0,12), ha='center', fontsize=10, fontweight='bold')
        ax2.annotate(f'{dora:.1f}s', (rank, dora), textcoords="offset points", 
                    xytext=(0,-18), ha='center', fontsize=10, fontweight='bold')
    
    ax2.set_title('Training Time vs Rank', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Rank', fontsize=12)
    ax2.set_ylabel('Training Time (seconds)', fontsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(min(min(lora_time), min(dora_time)) - 5, 
                 max(max(lora_time), max(dora_time)) + 10)
    
    # 设置x轴刻度
    ax2.set_xticks(ranks)
    ax2.set_xticklabels(ranks)

    # 3. 效率对比（准确率/训练时间）
    ax3 = axes[2] 
    lora_efficiency = [acc/time for acc, time in zip(lora_acc, lora_time)]
    dora_efficiency = [acc/time for acc, time in zip(dora_acc, dora_time)]
    
    ax3.plot(ranks, lora_efficiency, 'o-', label='LoRA', color=lora_color, linewidth=3, markersize=10)
    ax3.plot(ranks, dora_efficiency, 's-', label='DoRA', color=dora_color, linewidth=3, markersize=10)
    ax3.set_title('Efficiency (Accuracy/Time)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Rank', fontsize=12)
    ax3.set_ylabel('Accuracy per Second', fontsize=12)
    ax3.legend(fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    # 重要：在这里保存和关闭图表
    plt.tight_layout()
    plt.savefig('rank_comparison_plots.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print("Rank比较图表已保存为 rank_comparison_plots.png")
    
    # 打印详细分析
    print("\n" + "="*60)
    print("RANK对比分析总结:")
    print("="*60)
    
    print(f"\n准确率分析:")
    best_lora_rank = ranks[np.argmax(lora_acc)]
    best_dora_rank = ranks[np.argmax(dora_acc)]
    print(f"   LoRA最佳rank: {best_lora_rank} (准确率: {max(lora_acc):.4f})")
    print(f"   DoRA最佳rank: {best_dora_rank} (准确率: {max(dora_acc):.4f})")
    
    print(f"\n训练时间分析:")
    fastest_lora_rank = ranks[np.argmin(lora_time)]
    fastest_dora_rank = ranks[np.argmin(dora_time)]
    print(f"   LoRA最快训练rank: {fastest_lora_rank} ({min(lora_time):.1f}秒)")
    print(f"   DoRA最快训练rank: {fastest_dora_rank} ({min(dora_time):.1f}秒)")
    
    print(f"\nDoRA vs LoRA 对比:")
    better_count = 0
    for i, rank in enumerate(ranks):
        if dora_acc[i] > lora_acc[i]:
            better_count += 1
            print(f"   Rank {rank}: DoRA更好 (准确率 +{dora_acc[i]-lora_acc[i]:.4f}, 时间 {dora_time[i]-lora_time[i]:+.1f}s)")
        else:
            print(f"   Rank {rank}: LoRA更好 (准确率 {dora_acc[i]-lora_acc[i]:+.4f}, 时间 {dora_time[i]-lora_time[i]:+.1f}s)")
    
    print(f"\n总结: DoRA在 {better_count}/{len(ranks)} 个rank上准确率超越LoRA")
    
    # 计算平均时间开销
    avg_time_overhead = np.mean([(d-l)/l for d, l in zip(dora_time, lora_time)]) * 100
    print(f"DoRA平均时间开销: {avg_time_overhead:+.1f}%")
    
#######################################画图函数结束#########################



#######################################预设配置开始#########################


def get_debug_config():
    """调试配置"""
    return TrainingConfig(
        learning_rate=5e-5,
        num_train_epochs=1,
        train_samples=500,           
        test_samples=100,
        per_device_train_batch_size=32,
        evaluation_strategy="steps",
        eval_steps=3,                
        logging_steps=3,
        warmup_steps=10,
    )

def get_ultra_fast_config():
    """超快速配置"""
    return TrainingConfig(
        learning_rate=3e-5,
        num_train_epochs=1,        
        train_samples=1000,         
        test_samples=200,            
        per_device_train_batch_size=32,
        evaluation_strategy="steps",
        eval_steps=10,               
        logging_steps=10,
    )


def get_fast_config():
    """快速测试配置"""
    return TrainingConfig(
        learning_rate=3e-5,
        num_train_epochs=2,         
        train_samples=2000,          
        test_samples=400,            
        per_device_train_batch_size=16, 
        evaluation_strategy="steps",
        eval_steps=5,               
        logging_steps=5,           
        warmup_steps=50,            
    )

def get_medium_config():
    """中等规模配置 - 平衡速度和质量"""
    return TrainingConfig(
        learning_rate=2e-5,
        num_train_epochs=3,
        train_samples=5000,
        test_samples=1000,
        per_device_train_batch_size=16,
        evaluation_strategy="steps",
        eval_steps=20,
        logging_steps=20,
        warmup_steps=100,
        weight_decay=0.01,
    )

def get_high_quality_config():
    """高质量训练配置"""
    return TrainingConfig(
        learning_rate=1e-5,
        num_train_epochs=5,
        train_samples=15000,         
        test_samples=3000,          
        per_device_train_batch_size=8,
        evaluation_strategy="steps",
        eval_steps=50,               
        logging_steps=50,           
        warmup_steps=500,            
        weight_decay=0.01,
    )



#######################################预设配置结束#########################





if __name__ == "__main__":
    print("=" * 80)
    print("LoRA/DoRA 情感分析实验平台")
    print("=" * 80)
    print(f"设备: {device}")
    print(f"数据集: IMDB ({dataset_source})")
    print(f"基础模型: DistilBERT")
    print("=" * 80)
    
    print("\n选择实验类型:")
    print("1. 模型性能比较 (预训练 vs LoRA vs DoRA vs 全微调)")
    print("2. Rank影响分析 (比较不同rank的LoRA和DoRA)")
    
    while True:
        try:
            experiment_choice = int(input("\n请选择实验类型 (1-2): "))
            if experiment_choice in [1, 2]:
                break
            else:
                print("请输入1或2")
        except ValueError:
            print("请输入有效数字")
    
    # 选择配置
    print("\n选择训练配置:")
    print("1. 调试配置 (500样本，1轮训练) - 约30秒")
    print("2. 快速配置 (2000样本，2轮训练) - 约2-3分钟") 
    print("3. 中等配置 (5000样本，3轮训练) - 约5-8分钟")
    print("4. 高质量配置 (15000样本，5轮训练) - 约15-25分钟")
    
    while True:
        try:
            config_choice = int(input("\n请选择配置 (1-4): "))
            if 1 <= config_choice <= 4:
                break
            else:
                print("请输入1-4之间的数字")
        except ValueError:
            print("请输入有效数字")
    
    # 获取配置
    if config_choice == 1:
        training_config = get_debug_config()
    elif config_choice == 2:
        training_config = get_fast_config()
    elif config_choice == 3:
        training_config = get_medium_config()
    else:
        training_config = get_high_quality_config()
    
    # LoRA配置
    lora_config = LoRAConfig(rank=8, alpha=16)
    
    print(f"\n配置确认:")
    print(f"   训练样本: {training_config.train_samples:,}")
    print(f"   测试样本: {training_config.test_samples:,}")
    print(f"   训练轮数: {training_config.num_train_epochs}")
    print(f"   LoRA rank: {lora_config.rank}")
    
    confirm = input("\n开始实验？(y/n): ").lower().strip()
    if confirm not in ['y', 'yes', '是']:
        print("实验已取消")
        exit()
    
    print("\n" + "=" * 20 + " 实验开始 " + "=" * 20)
    start_time = time.time()
    
    try:
        if experiment_choice == 1:
            # 模型性能比较
            print("\n执行模型性能比较实验...")
            results = experiment_compare_models(
                training_config=training_config,
                lora_config=lora_config,
                include_full_finetune=True,
                include_pretrained=True
            )
            
            # 生成图表
            try:
                print("\n正在生成对比图表...")
                plot_model_comparison_results(f'model_comparison_results_rank{lora_config.rank}.json')
                print("图表已保存为 model_comparison_plots.png")
            except Exception as e:
                print(f"绘图失败: {e}")
        
        elif experiment_choice == 2:
            # Rank影响分析
            print("\n执行Rank影响分析实验...")
            ranks = [4, 8, 16] if config_choice <= 2 else [4, 8, 16, 32, 64]
            
            results = experiment_rank_comparison(
                training_config=training_config,
                ranks=ranks,
                methods=['LoRA', 'DoRA']
            )
            
            # 显示结果
            print("\n" + "=" * 60)
            print("Rank比较实验结果:")
            print("=" * 60)
            for method in ['LoRA', 'DoRA']:
                print(f"\n{method} 结果:")
                print(f"{'Rank':<6} {'准确率':<8} {'训练时间(s)':<12} {'参数数':<10}")
                print("-" * 40)
                for rank in ranks:
                    if str(rank) in results[method]:
                        result = results[method][str(rank)]
                        print(f"{rank:<6} {result['accuracy']:<8.4f} {result['train_time']:<12.1f} {result['trainable_params']:<10,}")
            
            # 生成图表
            try:
                print("\n正在生成Rank对比图表...")
                plot_rank_comparison_results(f'rank_comparison_results_{"-".join(map(str, ranks))}.json')
                print("图表已保存为 rank_comparison_plots.png")
            except Exception as e:
                print(f"绘图失败: {e}")
        
        total_time = time.time() - start_time
        print(f"\n实验全部完成！总用时: {total_time/60:.1f}分钟")
        
        print("\n" + "=" * 60)
        print("实验完成！您可以:")
        print("1. 查看生成的图表文件")
        print("2. 检查保存的JSON结果文件")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n\n实验被用户中断")
    except Exception as e:
        print(f"\n实验出现错误: {e}")
        import traceback
        traceback.print_exc()