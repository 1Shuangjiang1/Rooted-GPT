import pandas as pd
import numpy as np
import json
import pickle
import os
from sklearn.tree import DecisionTreeClassifier, _tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class MedicalTreeTrainer:
    def __init__(self, output_dir='models'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        self.encoders = {} # 存储编码器，预测时要把 'Male' 转回 1

    def train_and_export(self, df, target_col, dataset_name, max_depth=5):
        """
        核心流程：编码 -> 训练 -> 评估 -> 导出JSON -> 保存模型
        """
        print(f"\n🚀 开始训练: {dataset_name} ...")
        # [修复1]：如果发现 'id' 列，直接杀掉！
        if 'id' in df.columns:
            print(f"🔪 检测到 'id' 列，正在剔除以防止作弊...")
            df = df.drop(columns=['id'])
        # 1. 数据预处理：将所有 String 列转为 Int (Label Encoding)
        df_encoded = df.copy()
        feature_cols = [c for c in df.columns if c != target_col]
   
        # 记录特征的类型信息，用于生成 JSON 时的元数据
        feature_info = {}
        
        for col in df_encoded.columns:
            if df_encoded[col].dtype == 'object':
                le = LabelEncoder()
                # 显式转换为字符串以防万一
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.encoders[f"{dataset_name}_{col}"] = le
                
                # 记录映射关系，方便后续把 0,1 还原成 'Male', 'Female'
                mapping = dict(zip(le.classes_, le.transform(le.classes_)))
                # 反转字典: {0: 'Female', 1: 'Male'}
                feature_info[col] = {int(v): k for k, v in mapping.items()}
            else:
                feature_info[col] = "numeric"

        X = df_encoded[feature_cols]
        y = df_encoded[target_col]

        # 2. 划分训练集测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 3. 训练决策树
        # max_depth 限制树的深度，防止过拟合，也让规则更容易被 LLM 理解
        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        clf.fit(X_train, y_train)

        # 4. 评估
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"✅ {dataset_name} 准确率: {acc:.4f}")

        # 5. 保存模型文件 (.pkl)
        model_path = os.path.join(self.output_dir, f"{dataset_name}_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(clf, f)
        
        # 6. ★ 导出为 JSON 规则 (这是给 Member B 还有双树融合算法用的)
        tree_json = self.tree_to_json(clf, feature_cols, feature_info)
        json_path = os.path.join(self.output_dir, f"{dataset_name}_rules.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(tree_json, f, indent=2, ensure_ascii=False)
            
        print(f"📦 模型与规则已保存至 {self.output_dir}/")

    def tree_to_json(self, tree_model, feature_names, feature_info):
        """
        将 sklearn 的决策树结构递归转换为标准 JSON 格式 (修复概率计算 Bug 版)
        """
        tree_ = tree_model.tree_
        
        def recurse(node):
            # 获取该节点所有类别的【加权】样本分布
            # 例如: [10.5, 20.0] 表示 Class0 有 10.5 个加权样本, Class1 有 20 个
            values = tree_.value[node][0]
            weighted_total = np.sum(values) # 计算加权总和
            
            # --- 1. 如果是叶子节点 ---
            if tree_.feature[node] == _tree.TREE_UNDEFINED:
                class_idx = np.argmax(values)
                
                # [修复点]: 分母改为 weighted_total，而不是 tree_.n_node_samples[node]
                confidence = float(values[class_idx] / weighted_total) if weighted_total > 0 else 0.0
                
                return {
                    "type": "leaf",
                    "result": int(class_idx), 
                    "samples": int(tree_.n_node_samples[node]), # 样本数展示原始的即可
                    "confidence": round(confidence, 4) # 保留4位小数
                }
            
            # --- 2. 如果是内部判断节点 ---
            feature_idx = tree_.feature[node]
            feature_name = feature_names[feature_idx]
            threshold = float(tree_.threshold[node])
            
            feat_type_map = feature_info.get(feature_name)
            
            node_info = {
                "type": "internal",
                "feature": feature_name,
                "threshold": threshold,
                "samples": int(tree_.n_node_samples[node]),
                "left": recurse(tree_.children_left[node]),
                "right": recurse(tree_.children_right[node])
            }
            
            if isinstance(feat_type_map, dict):
                node_info["description"] = f"Check {feature_name} <= {threshold}"
                
            return node_info

        return recurse(0)

# ================= 使用示例 =================
if __name__ == "__main__":
    trainer = MedicalTreeTrainer()
    
    # 1. 训练 Kidney
    try:
        df = pd.read_csv('clean_data/kidney_cleaned.csv')
        trainer.train_and_export(df, target_col='classification', dataset_name='Kidney', max_depth=6)
    except FileNotFoundError:
        print("未找到 kidney_cleaned.csv，请先运行清洗脚本。")

    # 2. 训练 Asthma
    try:
        df = pd.read_csv('clean_data/asthma_final.csv')
        trainer.train_and_export(df, target_col='Severity', dataset_name='Asthma', max_depth=15)
    except FileNotFoundError: pass

    # 3. 训练 Cardio
    try:
        df = pd.read_csv('clean_data/cardio_cleaned.csv')
        # id 列对预测无用，必须去掉
        if 'id' in df.columns: df.drop(columns=['id'], inplace=True)
        trainer.train_and_export(df, target_col='cardio', dataset_name='Cardio', max_depth=5)
    except FileNotFoundError: pass

    # 4. 训练 Heart
    try:
        df = pd.read_csv('clean_data/heart_cleaned.csv')
        trainer.train_and_export(df, target_col='HeartDisease', dataset_name='Heart', max_depth=5)
    except FileNotFoundError: pass

    # 5. 训练 Diabetes
    try:
        df = pd.read_csv('clean_data/diabetes_cleaned.csv')
        trainer.train_and_export(df, target_col='Outcome', dataset_name='Diabetes', max_depth=5)
    except FileNotFoundError: pass