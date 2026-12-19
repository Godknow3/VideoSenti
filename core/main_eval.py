from main import run

if __name__ == "__main__":
    # 复用训练入口的参数和数据划分，只加载权重并执行评测。
    run(evaluate=True)
