import pandas as pd
import numpy as np
import re

class MedicalDataCleaner:
    def __init__(self):
        print("🔧 初始化医疗数据清洗器...")

    def clean_kidney(self, file_path):
        """
        清洗慢性肾病数据 (Kidney)
        特点：含有大量 '\t', '?', 且数值列混杂字符
        """
        print(f"Processing Kidney Data: {file_path}")
        # 1. 预处理：将 '?' 和 '\t?' 视为 NaN
        df = pd.read_csv(file_path, na_values=['?', '\t?'])
        
        # 2. 清洗列名和字符串值 (去除首尾空格)
        df.columns = df.columns.str.strip()
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].str.strip()

        # 3. 修正具体的错别字 (Mapping)
        replace_map = {
            'dm': {'\tno': 'no', '\tyes': 'yes', ' yes': 'yes'},
            'cad': {'\tno': 'no'},
            'classification': {'ckd\t': 'ckd'}
        }
        df.replace(replace_map, inplace=True)
        
        # 4. 强制转换被误读为 Object 的数值列 (pcv, wc, rc)
        num_cols_fixed = ['pcv', 'wc', 'rc']
        for col in num_cols_fixed:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                # 简单填充：用中位数填补缺失
                df[col].fillna(df[col].median(), inplace=True)

        # 5. 填充其他数值列 (Age, BP 等)
        for col in df.select_dtypes(include=[np.number]).columns:
             df[col].fillna(df[col].median(), inplace=True)

        # 6. 填充分类列 (用众数)
        for col in df.select_dtypes(include=['object']).columns:
            df[col].fillna(df[col].mode()[0], inplace=True)

        return df

    def clean_asthma(self, file_path):
        """
        清洗哮喘数据 (Asthma)
        特点：已被 One-Hot 编码，需要逆向还原为 Enum，方便 LLM 交互
        """
        print(f"Processing Asthma Data: {file_path}")
        df = pd.read_csv(file_path)
        
        # 1. 还原 Age_Group
        age_cols = [c for c in df.columns if c.startswith('Age_')]
        if age_cols:
            df['Age_Group'] = df[age_cols].idxmax(axis=1).apply(lambda x: x.replace('Age_', ''))
            df.drop(columns=age_cols, inplace=True)
            
        # 2. 还原 Gender
        gender_cols = [c for c in df.columns if c.startswith('Gender_')]
        if gender_cols:
            df['Gender'] = df[gender_cols].idxmax(axis=1).apply(lambda x: x.replace('Gender_', ''))
            df.drop(columns=gender_cols, inplace=True)
            
        # 3. 还原 Severity (Target)
        severity_cols = [c for c in df.columns if c.startswith('Severity_')]
        if severity_cols:
            df['Severity'] = df[severity_cols].idxmax(axis=1).apply(lambda x: x.replace('Severity_', ''))
            df.drop(columns=severity_cols, inplace=True)

        return df

    def clean_cardio(self, file_path):
        """
        清洗心血管数据 (Cardio)
        特点：分隔符为 ';', 年龄单位为天, 含有离群值
        """
        print(f"Processing Cardio Data: {file_path}")
        # 1. 指定分隔符
        df = pd.read_csv(file_path, sep=';')
        
        # 2. 年龄转换：天 -> 岁
        if df['age'].mean() > 150: # 简单的检查，防止重复运行
            df['age'] = (df['age'] / 365).round().astype(int)
            
        # 3. 剔除荒谬的血压数据 (清洗脏数据)
        # 收缩压 (ap_hi) 正常范围大概 50-250, 舒张压 (ap_lo) 30-150
        df = df[(df['ap_hi'] >= 50) & (df['ap_hi'] <= 250)]
        df = df[(df['ap_lo'] >= 30) & (df['ap_lo'] <= 150)]
        
        return df

    def clean_heart(self, file_path):
        """
        清洗心脏病数据 (Heart)
        特点：包含字符串枚举 (M/F, ATA/NAP), 需要编码为数字以便决策树训练
        """
        print(f"Processing Heart Data: {file_path}")
        df = pd.read_csv(file_path)
        
        # 这里为了保持可解释性，我们暂且不转成纯数字 0,1,2，
        # 而是保留清洗后的状态。如果 sklearn 报错，可以使用 pd.get_dummies 或 LabelEncoder
        # 毕设中为了让 Member B 好理解，我们保持 String 格式，
        # 但训练时记得在代码里用 LabelEncoder 转换。
        
        # 仅做基本的空值检查
        df.dropna(inplace=True)
        return df

    def clean_diabetes(self, file_path):
        """
        清洗糖尿病数据 (Diabetes)
        特点：很多生理指标为 0，实为缺失值
        """
        print(f"Processing Diabetes Data: {file_path}")
        df = pd.read_csv(file_path)
        
        # 这些列里的 0 其实是缺失值
        invalid_zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        
        for col in invalid_zero_cols:
            if col in df.columns:
                # 将 0 替换为 NaN
                df[col] = df[col].replace(0, np.nan)
                # 用中位数填充 (比均值更鲁棒)
                df[col].fillna(df[col].median(), inplace=True)
                
        return df

# ================= 使用示例 =================
if __name__ == "__main__":
    cleaner = MedicalDataCleaner()
    
    # 假设你的文件都在当前目录下
    # 1. 清洗 Kidney
    df_kidney = cleaner.clean_kidney('standard data/data/kidney_disease.csv')
    df_kidney.to_csv('kidney_cleaned.csv', index=False)
    
    # 2. 清洗 Asthma
    df_asthma = cleaner.clean_asthma('standard data/data/Asthma_Disease_Prediction.csv')
    df_asthma.to_csv('asthma_cleaned.csv', index=False)
    
    # 3. 清洗 Cardio
    df_cardio = cleaner.clean_cardio('standard data/data/cardio_train.csv')
    df_cardio.to_csv('cardio_cleaned.csv', index=False)
    
    # 4. 清洗 Heart
    df_heart = cleaner.clean_heart('standard data/data/heart.csv')
    df_heart.to_csv('heart_cleaned.csv', index=False)
    
    # 5. 清洗 Diabetes
    df_diabetes = cleaner.clean_diabetes('standard data/data/diabetes.csv')
    df_diabetes.to_csv('diabetes_cleaned.csv', index=False)
        
    print("所有数据清洗完成！Ready for Decision Tree Training.")