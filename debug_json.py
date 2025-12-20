import json
import glob
import os

# 设定你的 data 目录路径
data_dir = 'data' 
json_files = glob.glob(os.path.join(data_dir, '*.json'))

print(f"🔍 开始检查 {data_dir} 目录下的 {len(json_files)} 个文件...\n")

for file_path in json_files:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            json.load(f)
        print(f"✅ {os.path.basename(file_path)} --- 格式正确")
    except json.JSONDecodeError as e:
        print(f"\n❌ 发现错误！文件: {os.path.basename(file_path)}")
        print(f"   错误行号: 第 {e.lineno} 行")
        print(f"   错误原因: {e.msg}")
        print("   -> 请检查该行附近，是否多了一个逗号 ',' 或者少了一个引号 '\"'\n")