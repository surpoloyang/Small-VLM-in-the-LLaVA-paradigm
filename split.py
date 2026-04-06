import pyarrow.parquet as pq
import pandas as pd
from sklearn.model_selection import train_test_split
import json
import numpy as np
from tqdm import tqdm

def split_i2t_dataset_iterative(pretrain_data_path, train_ratio=0.999, random_state=42, batch_size=10000):
    """
    使用迭代器方式将图像描述数据集划分为训练集和测试集
    """
    # 首先获取总行数（用于计算比例）
    parquet_file = pq.ParquetFile(pretrain_data_path)
    total_rows = parquet_file.metadata.num_rows
    print(f"总数据量: {total_rows}")
    
    # 计算训练集和测试集的大小
    train_size = int(total_rows * train_ratio)
    test_size = total_rows - train_size
    
    # 生成随机索引
    np.random.seed(random_state)
    indices = np.random.permutation(total_rows)
    train_indices = set(indices[:train_size])
    
    # 用于存储划分后的数据
    train_batches = []
    test_batches = []
    
    # 使用迭代器逐批次读取
    current_pos = 0
    print("开始划分数据集...")
    
    for batch in tqdm(parquet_file.iter_batches(batch_size=batch_size), desc="Processing batches"):
        # 将RecordBatch转换为DataFrame
        batch_df = batch.to_pandas()
        
        # 获取当前批次的行索引范围
        batch_indices = list(range(current_pos, current_pos + len(batch_df)))
        
        # 划分当前批次的数据
        train_mask = [i in train_indices for i in batch_indices]
        test_mask = [not m for m in train_mask]
        
        train_batch = batch_df[train_mask]
        test_batch = batch_df[test_mask]
        
        if len(train_batch) > 0:
            train_batches.append(train_batch)
        if len(test_batch) > 0:
            test_batches.append(test_batch)
        
        current_pos += len(batch_df)
    
    # 合并所有批次
    train_df = pd.concat(train_batches, ignore_index=True) if train_batches else pd.DataFrame()
    test_df = pd.concat(test_batches, ignore_index=True) if test_batches else pd.DataFrame()
    
    print(f"训练集大小: {len(train_df)}")
    print(f"测试集大小: {len(test_df)}")
    
    return train_df, test_df

# 使用示例
pretrain_data_path = '/root/autodl-tmp/minimind-v_dataset/pretrain_i2t.parquet'
train_df, test_df = split_i2t_dataset_iterative(pretrain_data_path)

# 保存为parquet格式
train_df.to_parquet('/root/autodl-tmp/minimind-v_dataset/pretrain_train_i2t.parquet', index=False)
test_df.to_parquet('/root/autodl-tmp/minimind-v_dataset/pretrain_test_i2t.parquet', index=False)