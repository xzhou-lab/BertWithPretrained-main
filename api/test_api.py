import requests
import json
import time

# API基础URL
BASE_URL = "http://localhost:8000"

# 测试健康检查接口
def test_health_check():
    """测试健康检查接口"""
    url = f"{BASE_URL}/health"
    try:
        response = requests.get(url)
        print(f"健康检查 - 状态码: {response.status_code}")
        print(f"响应内容: {response.json()}")
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        print("健康检查 - 连接失败，请确保API服务已启动")
        return False

# 测试根接口
def test_root():
    """测试根接口"""
    url = f"{BASE_URL}/"
    try:
        response = requests.get(url)
        print(f"根接口 - 状态码: {response.status_code}")
        print(f"响应内容: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"根接口 - 测试失败: {str(e)}")
        return False

# 测试相似度计算接口
def test_compute_similarity(sentence1, sentence2):
    """测试相似度计算接口"""
    url = f"{BASE_URL}/compute_similarity"
    payload = {
        "sentence1": sentence1,
        "sentence2": sentence2
    }
    headers = {'Content-Type': 'application/json'}
    
    try:
        # 记录请求时间
        start_time = time.time()
        
        # 发送请求
        response = requests.post(url, data=json.dumps(payload), headers=headers)
        
        # 计算响应时间
        response_time = time.time() - start_time
        
        print(f"相似度计算 - 状态码: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"句子1: '{sentence1}'")
            print(f"句子2: '{sentence2}'")
            print(f"相似度分数: {result['similarity_score']}")
            print(f"响应消息: {result['message']}")
            print(f"响应时间: {response_time:.4f}秒")
        else:
            print(f"请求失败: {response.text}")
        
        return response.status_code == 200
        
    except Exception as e:
        print(f"相似度计算 - 测试失败: {str(e)}")
        return False

# 运行测试套件
def run_test_suite():
    """运行完整的测试套件"""
    print("===== 开始测试文本相似度API =====")
    
    # 先检查服务是否启动
    if not test_health_check():
        print("API服务未启动或不可用，请先启动服务再运行测试")
        print("启动命令: python text_similarity_api.py")
        return
    
    # 测试根接口
    print("\n----- 测试根接口 -----")
    test_root()
    
    # 测试相似度计算接口 - 相同句子
    print("\n----- 测试相同句子的相似度 -----")
    test_compute_similarity("我喜欢吃苹果", "我喜欢吃苹果")
    
    # 测试相似度计算接口 - 相似句子
    print("\n----- 测试相似句子的相似度 -----")
    test_compute_similarity("我喜欢吃苹果", "我爱吃苹果")
    
    # 测试相似度计算接口 - 不同句子
    print("\n----- 测试不同句子的相似度 -----")
    test_compute_similarity("我喜欢吃苹果", "今天天气真好")
    
    # 测试相似度计算接口 - 更长的句子
    print("\n----- 测试较长句子的相似度 -----")
    test_compute_similarity(
        "深度学习是机器学习的一个分支，它试图使用包含多个处理层的人工神经网络来对数据进行高级抽象。",
        "深度学习作为机器学习的重要分支，通过多层人工神经网络结构实现对数据的高层次特征提取和抽象。"
    )
    
    print("\n===== 测试完成 =====")

# 主函数
if __name__ == "__main__":
    run_test_suite()