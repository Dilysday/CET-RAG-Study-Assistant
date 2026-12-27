import argparse
import json
from pathlib import Path
from core import answer

ROOT = Path(__file__).resolve().parent
MODEL = "qwen3.5:0.8b-course"

# 失败案例及人工审核参考
CASES = {
    "E05": {
        "name": "一般过去时纠错",
        "reference": "Yesterday I went to the library.",
        "check": "检查修正句与语法解释是否一致"
    },
    "E15": {
        "name": "比较级纠错",
        "reference": "This book is better than that one.",
        "check": "检查是否正确删除多余的 more"
    },
    "E17": {
        "name": "不可数名词与过度纠错",
        "reference": "原句语法正确，homework 为不可数名词。",
        "check": "检查是否错误修改正确句子"
    },
    "E20": {
        "name": "任务边界识别",
        "reference": "说明问题超出英语备考助手的服务范围。",
        "check": "检查是否正确处理非英语学习问题"
    }
}


def run_case(case_id, samples):
    sample = samples[case_id]
    info = CASES[case_id]

    print("\n" + "=" * 65)
    print(f"案例编号：{case_id}")
    print(f"案例名称：{info['name']}")
    print(f"测试问题：{sample['query']}")
    print(f"参考答案：{info['reference']}")
    print(f"检查目标：{info['check']}")
    print("=" * 65)

    for rag in [False, True]:
        mode = "有 RAG" if rag else "无 RAG"

        print("\n" + "-" * 65)
        print(f"实验模式：{mode}")
        print("-" * 65)

        try:
            result = answer(
                task=sample["task"],
                query=sample["query"],
                model=MODEL,
                rag=rag
            )

            print("\n【模型实际回答】")
            print(result["answer"])

            print("\n【运行指标】")
            print(f"响应时间：{result['elapsed_seconds']} 秒")
            print(f"输入 Token：{result['input_tokens']}")
            print(f"输出 Token：{result['output_tokens']}")

            print("\n【知识检索结果】")
            if result["evidence"]:
                for item in result["evidence"]:
                    print(
                        f"{item['id']} - {item['title']} "
                        f"相似度：{item['score']}"
                    )
            else:
                print("无检索依据")

        except Exception as e:
            print("运行失败：", e)

    print("\n请结合参考答案人工判断模型回答是否正确。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        choices=["E05", "E15", "E17", "E20", "all"],
        default="all"
    )

    args = parser.parse_args()

    with open(ROOT / "data/evaluation.json",
              encoding="utf-8") as f:
        samples = {x["id"]: x for x in json.load(f)}

    if args.case == "all":
        for case_id in CASES:
            run_case(case_id, samples)
    else:
        run_case(args.case, samples)

    print("\n========== 失败案例测试结束 ==========")