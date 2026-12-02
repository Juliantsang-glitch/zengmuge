from pathlib import Path
import fitz
import json
import re
import requests
import os


# ============================================================
# 1. 基础参数配置
# ============================================================

# PDF 病例报告路径
PDF_PATH = Path("medical_case.pdf")

# JSON 输出路径
OUTPUT_PATH = Path("medical_entities.json")


# ============================================================
# 2. 读取 PDF 病例报告
# ============================================================

def read_pdf(pdf_path):
    """
    读取 PDF 文件中的文本信息。

    Args:
        pdf_path: PDF 文件路径

    Returns:
        完整的病例报告文本
    """

    if not pdf_path.exists():
        raise FileNotFoundError(f"找不到 PDF 文件: {pdf_path}")

    doc = fitz.open(pdf_path)

    text_content = []

    for page_num, page in enumerate(doc):
        page_text = page.get_text("text")

        if page_text.strip():
            text_content.append(
                f"\n--- Page {page_num + 1} ---\n"
                + page_text
            )

    doc.close()

    full_text = "\n".join(text_content)

    if not full_text.strip():
        raise ValueError(
            "PDF 中没有提取到文本，可能是扫描版 PDF，"
            "需要先进行 OCR 识别。"
        )

    return full_text


# ============================================================
# 3. 构造医学实体提取 Prompt
# ============================================================

def build_prompt(case_text):
    """
    将病例报告文本和提示词组合。

    Args:
        case_text: 从 PDF 中提取的病例文本

    Returns:
        完整 Prompt
    """

    # TODO 1:
    # 在这里填写你自己的医学实体提取提示词。

    system_prompt = """
    你是专业的医疗从业者，请从下面的病例报告中提取以下医学实体：
    1.患者基本信息（性别、年龄等基本背景）
    2.主要症状
    3。既往史
    4.诊断结果
    5.治疗方案

    并根据提取的以上内容，结构化输出对应的json文件
    """

    user_prompt = f"""
    以下是需要进行医学实体提取的病例报告：

    {case_text}

    请根据要求提取医学实体，并返回结构化结果。
    """

    return system_prompt, user_prompt


# ============================================================
# 4. 调用 Qwen 大模型 API
# ============================================================

def call_qwen_api(system_prompt, user_prompt):
    """
    调用阿里云百炼 Qwen API。

    Args:
        system_prompt: 系统提示词
        user_prompt: 用户提示词

    Returns:
        模型生成的文本内容
    """

    # 1. API 配置
    api_key = os.getenv("DASHSCOPE_API_KEY")

    if not api_key:
        raise ValueError(
            "未检测到 DASHSCOPE_API_KEY，请先配置 API Key。"
        )

    # 北京地域的 OpenAI 兼容接口
    api_url = (
        "https://dashscope.aliyuncs.com/"
        "compatible-mode/v1/chat/completions"
    )

    # 模型名称，可以根据需要修改
    model_name = "qwen-plus"

    # 2. 构造请求头
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # 3. 构造请求数据
    payload = {
        "model": model_name,

        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        # 控制模型输出的随机性
        "temperature": 0.1,

        # 最大输出 Token 数量
        "max_tokens": 8192
    }

    # 4. 发送 API 请求
    try:
        response = requests.post(
            api_url,
            headers=headers,
            json=payload,
            timeout=180
        )

        # 检查 HTTP 请求是否成功
        response.raise_for_status()

        # 5. 解析 API 返回结果
        result = response.json()

        # 提取模型生成的文本
        model_response = (
            result["choices"][0]["message"]["content"]
        )

        if not model_response:
            raise ValueError("Qwen 返回了空内容。")

        return model_response

    except requests.exceptions.Timeout:
        raise RuntimeError("Qwen API 请求超时，请重试。")

    except requests.exceptions.HTTPError:
        print("API 请求失败：", response.text)
        raise

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"API 网络请求异常：{e}")

    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(
            f"无法解析 Qwen API 返回结果：{e}"
        )


# ============================================================
# 5. 解析大模型返回的 JSON
# ============================================================

def parse_model_response(response_text):
    """
    解析 Qwen 返回的结构化内容。

    Args:
        response_text: 大模型返回的原始文本

    Returns:
        Python 字典或列表
    """

    response_text = response_text.strip()

    # 去除可能存在的 Markdown 代码块标记
    response_text = re.sub(
        r"^```(?:json)?\s*",
        "",
        response_text,
        flags=re.IGNORECASE
    )

    response_text = re.sub(
        r"\s*```$",
        "",
        response_text
    )

    # 直接解析 JSON
    try:
        result = json.loads(response_text)
        return result

    except json.JSONDecodeError:
        pass

    # 如果模型在 JSON 前后添加了其他文字，
    # 尝试提取其中的 JSON 对象或数组。
    match = re.search(
        r"(\{[\s\S]*\}|\[[\s\S]*\])",
        response_text
    )

    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError as e:
            raise ValueError(
                f"模型返回的 JSON 格式不正确: {e}"
            )

    raise ValueError(
        "无法从模型返回内容中提取有效 JSON。"
    )


# ============================================================
# 6. 保存 JSON 文件
# ============================================================

def save_json(data, output_path):
    """
    将结构化医学实体保存为 JSON 文件。

    Args:
        data: 解析后的结构化数据
        output_path: 输出文件路径
    """

    with open(output_path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"JSON 文件保存成功: {output_path.resolve()}")


# ============================================================
# 7. 主程序
# ============================================================

def main():

    print("========== 医学实体提取系统启动 ==========")

    # Step 1: 读取 PDF
    print("\n[1/5] 正在读取 PDF 病例报告...")

    case_text = read_pdf(PDF_PATH)

    print(f"PDF 文本提取成功，共 {len(case_text)} 个字符。")


    # Step 2: 构造 Prompt
    print("\n[2/5] 正在构造 Prompt...")

    system_prompt, user_prompt = build_prompt(case_text)


    # Step 3: 调用 Qwen API
    print("\n[3/5] 正在调用 Qwen 大模型...")

    response_text = call_qwen_api(
        system_prompt,
        user_prompt
    )

    print("模型返回成功。")


    # Step 4: 解析模型返回结果
    print("\n[4/5] 正在解析结构化数据...")

    structured_data = parse_model_response(response_text)

    print("JSON 解析成功。")


    # Step 5: 保存 JSON
    print("\n[5/5] 正在保存 JSON 文件...")

    save_json(
        structured_data,
        OUTPUT_PATH
    )

    print("\n========== 医学实体提取完成 ==========")


if __name__ == "__main__":
    main()
