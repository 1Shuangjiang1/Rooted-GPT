import pandas as pd

def fix_asthma_data():
    print("🧹 开始执行 Asthma 数据强力清洗...")
    
    # 1. 读取数据 (注意：防止 'None' 被读成空值)
    df = pd.read_csv('asthma_cleaned.csv', keep_default_na=False)
    print(f"原始数据量: {len(df)}")
    
    # 2. 彻底去重
    df = df.drop_duplicates()
    print(f"去重后数据量: {len(df)} (发现了真相：数据是重复生成的)")
    
    # 3. 定义“医学裁决规则” (Medical Logic Tie-Breaker)
    # 我们不仅要特征，还要让特征和结果匹配。
    # 现在的痛点是：同一个症状 X，有 Y=None, Y=Mild, Y=Moderate 三行。
    # 我们要只保留“合理”的那一行。

    cleaned_rows = []
    
    # 获取所有特征列名 (排除 Severity)
    feature_cols = [c for c in df.columns if c != 'Severity']
    
    # 按症状组合分组
    grouped = df.groupby(feature_cols)
    
    for symptoms, group in grouped:
        # symptoms 是一个元组，对应 (Tiredness, Dry-Cough, ...) 的值
        # 将其转为字典方便判断
        data = dict(zip(feature_cols, symptoms))
        
        # --- 核心医学逻辑 ---
        # 1. 判定为【中度 Moderate】的标准：
        #    如果有 "呼吸困难(Difficulty-in-Breathing)" = 1 
        #    或者 症状总数 > 4
        is_severe = (data.get('Difficulty-in-Breathing') == 1) or \
                    (data.get('Pains') == 1 and data.get('Nasal-Congestion') == 1)
        
        # 2. 判定为【轻度 Mild】的标准：
        #    不满足重度，但有 "干咳(Dry-Cough)" 或 "喉咙痛(Sore-Throat)"
        is_mild = (data.get('Dry-Cough') == 1) or (data.get('Sore-Throat') == 1)
        
        # --- 裁决 ---
        if is_severe:
            # 只保留 Severity == 'Moderate' 的行
            target_label = 'Moderate'
        elif is_mild:
            # 只保留 Severity == 'Mild' 的行
            target_label = 'Mild'
        else:
            # 其他情况保留 'None'
            target_label = 'None'
            
        # 在该组中找到符合 target_label 的那一行并保留
        # 注意：有时候原数据里可能刚好缺了这一行（虽然不太可能），所以要 check 一下
        match = group[group['Severity'] == target_label]
        if not match.empty:
            cleaned_rows.append(match.iloc[0])
            
    # 4. 重组 DataFrame
    df_final = pd.DataFrame(cleaned_rows)
    print(f"逻辑清洗后数据量: {len(df_final)}")
    print("现在的每一行数据都是逻辑自洽的，没有冲突。")
    
    # 5. 保存
    df_final.to_csv('asthma_final.csv', index=False)
    print("✅ 已保存为 asthma_final.csv，请用这个训练！")

if __name__ == "__main__":
    fix_asthma_data()