import json
import os
import glob

# ================= 配置路径 =================
DATA_DIR = 'data'           # 特征定义文件目录
MODELS_DIR = 'models'       # 决策树规则目录
IO_DIR = 'io'               # 交互文件目录
SESSION_FILE = os.path.join(IO_DIR, 'session_db.json')
INPUT_FILE = os.path.join(IO_DIR, 'input.json')
OUTPUT_FILE = os.path.join(IO_DIR, 'output.json')

# ================= 模块1：知识库加载器 =================
class FeatureKnowledgeBase:
    def __init__(self):
        self.schemas = {}
        self._load_all_schemas()

    def _load_all_schemas(self):
        """自动加载 data 目录下所有的 json 特征定义"""
        # 确保目录存在
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)
            
        json_files = glob.glob(os.path.join(DATA_DIR, '*.json'))
        
        # 映射关系：文件名关键词 -> 标准疾病代号
        name_map = {
            'Asthma': 'Asthma',
            'Cardiovascular': 'Cardio',
            'diabetes': 'Diabetes',
            'Heart': 'Heart',
            'Kidney': 'Kidney'
        }

        for file_path in json_files:
            file_name = os.path.basename(file_path)
            disease_scope = None
            for key, val in name_map.items():
                if key.lower() in file_name.lower(): # 忽略大小写匹配
                    disease_scope = val
                    break
            
            if disease_scope:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        features_dict = {item['key']: item for item in data['features']}
                        self.schemas[disease_scope] = features_dict
                        print(f"✅ 已加载特征库: {disease_scope} ({len(features_dict)} 个特征)")
                except Exception as e:
                    print(f"⚠️ 加载 {file_name} 失败: {e}")

    def get_feature_info(self, disease_scope, feature_key):
        """获取特征详情"""
        scope_data = self.schemas.get(disease_scope, {})
        # 尝试直接获取
        info = scope_data.get(feature_key)
        
        # 如果没找到，尝试忽略大小写查找 (容错处理)
        if not info:
            for k, v in scope_data.items():
                if k.lower() == feature_key.lower():
                    info = v
                    break
        
        return info if info else {
            "name_cn": feature_key, 
            "type": "unknown", 
            "options": []
        }

# ================= 模块2：决策树引擎 (含映射修复) =================
class DecisionEngine:
    def __init__(self, kb):
        self.kb = kb
        self.trees = {}
        
        # 🌟 新增：关键映射表 (简写 -> 全称)
        # 如果树里用的是全称，而用户/特征表用的是简写，这里负责翻译
        self.key_mapping = {
            "Heart": {
                "cp": "ChestPainType",
                "trestbps": "RestingBP",
                "chol": "Cholesterol",
                "fbs": "FastingBS",
                "restecg": "RestingECG",
                "thalach": "MaxHR",
                "exang": "ExerciseAngina",
                "oldpeak": "Oldpeak",
                "slope": "ST_Slope",
                "age": "Age",
                "sex": "Sex",
                # 反向映射防止重复
                "ChestPainType": "ChestPainType",
                "RestingBP": "RestingBP",
                # ... 其他本身就是全称的不需要动
            }
        }

    def _get_real_key(self, scope, key):
        """将用户输入的简写 key 转换为树需要的全称 key"""
        scope_map = self.key_mapping.get(scope, {})
        # 优先查表，查不到就用原名
        return scope_map.get(key, key)

    def _load_tree(self, disease_scope):
        if disease_scope not in self.trees:
            model_path = os.path.join(MODELS_DIR, f"{disease_scope}_rules.json")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"未找到模型文件: {model_path}")
            
            with open(model_path, 'r', encoding='utf-8') as f:
                self.trees[disease_scope] = json.load(f)
        return self.trees[disease_scope]

    def predict(self, disease_scope, raw_memory):
        """核心推理逻辑"""
        try:
            tree = self._load_tree(disease_scope)
            
            # 🌟 预处理记忆：把 memory 里的 key 也映射一遍，防止匹配不上
            clean_memory = {}
            for k, v in raw_memory.items():
                real_k = self._get_real_key(disease_scope, k)
                clean_memory[real_k] = v
                
            return self._traverse(tree, clean_memory, disease_scope)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"status": "error", "msg": str(e)}

    def _traverse(self, node, memory, scope):
        # 1. 叶子节点
        if node['type'] == 'leaf':
            return {
                "status": "finished",
                "result": {
                    "label": node['result'],
                    "probability": round(node.get('confidence', 1.0), 4)
                }
            }

        # 2. 获取树节点要求的特征 Key (例如 ChestPainType)
        tree_feature_key = node['feature']
        
        # 3. UNKNOWN 处理
        if tree_feature_key in memory and memory[tree_feature_key] == "UNKNOWN":
            return self._handle_unknown(node, memory, scope)

        # 4. 特征缺失 (需要追问)
        if tree_feature_key not in memory:
            # 🌟 关键点：树用的是 ChestPainType，但发给 B 的特征表里可能是 cp
            # 我们需要去 knowledge base 里找对应的中文描述
            # 尝试直接找，或者通过映射找
            feature_info = self.kb.get_feature_info(scope, tree_feature_key)
            
            # 如果没找到，尝试反向查找 (从简写找全称)
            if feature_info['type'] == 'unknown':
                 for k, v in self.key_mapping.get(scope, {}).items():
                     if v == tree_feature_key: # 找到了全称对应的简写
                         feature_info = self.kb.get_feature_info(scope, k)
                         break

            return {
                "status": "asking",
                "target_feature": tree_feature_key, 
                "feature_info": feature_info
            }

        # 5. 正常跳转
        val = memory[tree_feature_key]
        threshold = node['threshold']

        try:
            # 处理 String 类型的特征 (如 Sex: 'M'/'F')
            if isinstance(val, str):
                # 简单的 LabelEncoder 模拟逻辑
                # 如果你的树是 LabelEncoder 训练的，这里需要转换
                # 这里假设 Member A 已经处理好了输入转换，或者树本身支持
                pass 
            else:
                val = float(val)
        except:
            pass

        # 简单的数值比较
        # 注意：如果特征是字符串枚举（如 'M'），这里的 <= 比较可能不准确
        # 理想情况是 B 传回来的已经是数字，或者这里有一层 encoder
        if isinstance(val, (int, float)) and isinstance(threshold, (int, float)):
             if val <= threshold:
                return self._traverse(node['left'], memory, scope)
             else:
                return self._traverse(node['right'], memory, scope)
        else:
            # 如果是字符串，尝试转换映射 (针对 Heart 数据集的特殊补丁)
            # 假设 Sex: F=0, M=1
            val_map = {'F': 0, 'M': 1, 'N': 0, 'Y': 1, 'ATA': 0, 'NAP': 1, 'ASY': 2, 'TA': 3} # 示例
            v_num = val_map.get(str(val), 0)
            if v_num <= threshold:
                 return self._traverse(node['left'], memory, scope)
            else:
                 return self._traverse(node['right'], memory, scope)


    def _handle_unknown(self, node, memory, scope):
        left_res = self._traverse(node['left'], memory, scope)
        right_res = self._traverse(node['right'], memory, scope)

        n_total = node['samples']
        # 防止除以0
        if n_total == 0: n_total = 1
        
        w_left = node['left']['samples'] / n_total
        w_right = node['right']['samples'] / n_total

        if left_res['status'] == 'asking': return left_res
        if right_res['status'] == 'asking': return right_res

        final_prob = (left_res['result']['probability'] * w_left) + \
                     (right_res['result']['probability'] * w_right)
        
        final_label = left_res['result']['label'] if w_left > w_right else right_res['result']['label']

        return {
            "status": "finished",
            "result": {
                "label": final_label,
                "probability": round(final_prob, 4),
                "note": f"Inferred (missing: {node['feature']})"
            }
        }

# ================= 模块3：会话管理器 =================
class SessionManager:
    def __init__(self):
        self.kb = FeatureKnowledgeBase()
        self.engine = DecisionEngine(self.kb)
        
        if not os.path.exists(IO_DIR):
            os.makedirs(IO_DIR)
            
        if not os.path.exists(SESSION_FILE):
            with open(SESSION_FILE, 'w') as f: json.dump({}, f)

    def load_session(self, session_id):
        if not os.path.exists(SESSION_FILE): return {}
        try:
            with open(SESSION_FILE, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if not content: return {}
                data = json.loads(content)
        except Exception:
            return {}
        return data.get(session_id, {})

    def save_session(self, session_id, memory):
        data = {}
        if os.path.exists(SESSION_FILE):
            try:
                with open(SESSION_FILE, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content: data = json.loads(content)
            except: pass
            
        data[session_id] = memory
        with open(SESSION_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

    def run_cycle(self):
        print("\n🔄 等待读取 input.json ...")
        if not os.path.exists(INPUT_FILE):
            print("❌ 未找到 input.json")
            return

        try:
            with open(INPUT_FILE, 'r', encoding='utf-8') as f:
                input_data = json.load(f)
        except Exception as e:
            print(f"❌ 读取 input.json 失败: {e}")
            return

        session_id = input_data.get('session_id', 'default_user')
        disease_scope = input_data.get('disease_scope')
        new_features = input_data.get('new_features', {})

        if not disease_scope:
            print("❌ 错误：输入中缺少 'disease_scope'")
            return

        # 更新记忆
        memory = self.load_session(session_id)
        memory.update(new_features)
        self.save_session(session_id, memory)
        print(f"💾 当前特征 ({disease_scope}): {memory}")

        # 运行决策
        response = self.engine.predict(disease_scope, memory)

        # 写入结果
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(response, f, indent=2, ensure_ascii=False)
        
        print("✅ 决策完成 -> output.json")
        print("📤 输出:", json.dumps(response, ensure_ascii=False))

if __name__ == "__main__":
    app = SessionManager()
    app.run_cycle()