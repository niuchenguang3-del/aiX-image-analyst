import argparse
import base64
import os
import sys

from openai import OpenAI

PROVIDER_PRESETS = {
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4v-flash"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-vl-plus"),
    "deepseek": ("https://api.deepseek.com", "deepseek-v4-flash-vision-exp"),
    "doubao": ("https://ark.cn-beijing.volces.com/api/v3", "doubao-1-5-vision-pro-32k-250115"),
}

MIME_MAP = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
}


def load_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    secrets_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml"
    )
    if os.path.exists(secrets_path):
        try:
            import tomllib

            with open(secrets_path, "rb") as f:
                secrets = tomllib.load(f)
            for name in ("DEEPSEEK_API_KEY", "FREE_GLM_API_KEY"):
                key = (secrets.get(name) or "").strip()
                if key and not key.startswith("sk-在这里"):
                    return key
        except Exception:
            pass
    return ""


def main():
    parser = argparse.ArgumentParser(
        description="多平台视觉模型连通性测试（智谱 / 千问 / DeepSeek / 豆包）"
    )
    parser.add_argument("image", help="图片文件路径")
    parser.add_argument(
        "--provider",
        choices=list(PROVIDER_PRESETS),
        default="deepseek",
        help="平台预设（默认 deepseek）",
    )
    parser.add_argument("--key", default="", help="API Key（默认读环境变量或 secrets.toml）")
    parser.add_argument("--model", default="", help="覆盖预设的模型名")
    parser.add_argument("--base-url", default="", help="覆盖预设的接口地址")
    args = parser.parse_args()

    preset_base, preset_model = PROVIDER_PRESETS[args.provider]
    base_url = args.base_url or preset_base
    model = args.model or preset_model

    key = args.key or load_key()
    if not key:
        print("未找到 API Key：请用 --key 指定，或设置环境变量，或编辑 .streamlit/secrets.toml")
        sys.exit(1)
    if not os.path.exists(args.image):
        print(f"图片文件不存在：{args.image}")
        sys.exit(1)

    ext = os.path.splitext(args.image)[1].lower().lstrip(".")
    mime = MIME_MAP.get(ext, "image/jpeg")
    with open(args.image, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    client = OpenAI(api_key=key, base_url=base_url, timeout=120)
    print(f"发送图片（{mime}）到 {base_url}，模型：{model}")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个图片分析助手，请用中文简要描述图片内容。"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "请描述这张图片。"},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                },
            ],
            max_tokens=1024,
        )
    except Exception as exc:
        print(f"调用失败：{exc}")
        sys.exit(1)

    print("调用成功！")
    print("-" * 40)
    print(response.choices[0].message.content)
    print("-" * 40)
    if response.usage:
        u = response.usage
        print(f"token 用量：输入 {u.prompt_tokens} / 输出 {u.completion_tokens} / 合计 {u.total_tokens}")


if __name__ == "__main__":
    main()
