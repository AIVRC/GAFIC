from google import genai

API_KEY = "AIzaSyACuIGitV6V0qSP5BSMRupaJ46cfd7Adqk" 
client = genai.Client(api_key=API_KEY)

print("=== 正在查询你当前账号真正支持的 Gemini 模型 ===")
try:
    models = client.models.list()
    for m in models:
        # 我们只打印名字里带有 gemini 的模型
        if 'gemini' in m.name.lower():
            print(f"可用模型 -> {m.name}")
except Exception as e:
    print("获取列表失败，错误详情:", e)