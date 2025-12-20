import json
import os
import time
from decision_tree import SessionManager  # 导入您刚才写的核心系统

# ================= 模拟测试集 =================
TEST_CASES = [
    {
        "name": "Case 1: Heart - 冷启动测试",
        "desc": "新用户刚进来，什么都没说，系统应该根据决策树根节点发起提问。",
        "input": {
            "session_id": "test_user_001",
            "disease_scope": "Heart",
            "new_features": {} 
        }
    },
    {
        "name": "Case 2: Heart - 正常多轮对话 & 简写映射测试",
        "desc": "用户回答了上一步的问题（用的是简写 cp），系统应该能识别并进入下一层。",
        "input": {
            "session_id": "test_user_001",  # 沿用同一个用户，测试记忆功能
            "disease_scope": "Heart",
            "new_features": {
                "cp": "ATA"  # 注意：这里测试系统能否把 'cp' 自动映射为 'ChestPainType'
            }
        }
    },
    {
        "name": "Case 3: Asthma - 乱序输入测试",
        "desc": "用户没回答根节点，而是先说了个叶子节点的症状。系统应该记住它，但坚持问根节点。",
        "input": {
            "session_id": "test_user_002",
            "disease_scope": "Asthma",
            "new_features": {
                "Tiredness": 1  # 这是一个很深层的特征
            }
        }
    },
    {
        "name": "Case 4: Kidney - '不知道' (Unknown) 概率推断测试",
        "desc": "用户对某个关键特征说 UNKNOWN，系统应该不追问，而是给出概率加权的结果。",
        "input": {
            "session_id": "test_user_003",
            "disease_scope": "Kidney",
            "new_features": {
                "id": 1, # 这个是被忽略的
                "sc": "UNKNOWN" # 关键特征缺失
            }
        }
    },
    {
        "name": "Case 5: Diabetes - 一次性完结测试",
        "desc": "用户一口气把所有指标都说了，系统应该直接跳过询问，给出最终诊断。",
        "input": {
            "session_id": "test_user_004",
            "disease_scope": "Diabetes",
            "new_features": {
                "Pregnancies": 6,
                "Glucose": 148,
                "BloodPressure": 72,
                "SkinThickness": 35,
                "Insulin": 0,
                "BMI": 33.6,
                "DiabetesPedigreeFunction": 0.627,
                "Age": 50
            }
        }
    }
]

def run_tests():
    # 初始化系统
    print("🚀 初始化医疗决策系统...")
    app = SessionManager()
    
    # 清空旧的输出文件以便观察
    if os.path.exists('io/input.json'): os.remove('io/input.json')
    if os.path.exists('io/output.json'): os.remove('io/output.json')

    print(f"\n📦 共加载 {len(TEST_CASES)} 个测试用例，开始执行...\n")
    print("="*60)

    for i, case in enumerate(TEST_CASES):
        print(f"\n🧪 [测试 {i+1}/{len(TEST_CASES)}] {case['name']}")
        print(f"📝 场景: {case['desc']}")
        
        # 1. 写入模拟输入
        with open('io/input.json', 'w', encoding='utf-8') as f:
            json.dump(case['input'], f, indent=2, ensure_ascii=False)
        print(f"📨 B 发送: {json.dumps(case['input']['new_features'], ensure_ascii=False)}")

        # 2. 调用系统 (模拟 main.py 的运行)
        app.run_cycle()

        # 3. 读取并展示结果
        if os.path.exists('io/output.json'):
            with open('io/output.json', 'r', encoding='utf-8') as f:
                res = json.load(f)
            
            # 格式化打印结果
            status = res.get('status')
            print(f"✅ A 回复 (Status: {status}):")
            
            if status == 'asking':
                print(f"   👉 追问特征: {res.get('target_feature')}")
                print(f"   👉 问题素材: {res.get('feature_info', {}).get('name_cn')}")
            elif status == 'finished':
                result = res.get('result', {})
                print(f"   🏁 诊断完成!")
                print(f"   📊 结果: {result.get('label')} (置信度: {result.get('probability')})")
                if 'note' in result:
                    print(f"   ⚠️ 备注: {result['note']}")
        
        print("-" * 60)
        time.sleep(1) # 稍微停顿一下

if __name__ == "__main__":
    run_tests()