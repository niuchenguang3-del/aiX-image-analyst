import argparse
import base64
import os
import sys

from openai import OpenAI

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash-vision-exp"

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
                key = (tomllib.load(f).get("DEEPSEEK_API_KEY") or "").strip()
        except Exception:
            pass
    return key


def main():
    parser = argparse.ArgumentParser(description="DeepSeek 视觉模型连通性测试")
    parser.add_argument("image", help="图片文件路径")
    parser.add_argument("--key", default="", help="API Key（默认读环境变量或 secrets.toml）")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    key = args.key or load_key()
    if not key or key.startswith("sk-在这里"):
        print("未找到 API Key：请设置环境变量 DEEPSEEK_API_KEY，或编辑 .streamlit/secrets.toml")
        sys.exit(1)
    if not os.path.exists(args.image):
        print(f"图片文件不存在：{args.image}")
        sys.exit(1)

    ext = os.path.splitext(args.image)[1].lower().lstrip(".")
    mime = MIME_MAP.get(ext, "image/jpeg")
    with open(args.image, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    client = OpenAI(api_key=key, base_url=args.base_url, timeout=120)
    print(f"发送图片（{mime}）到 {args.base_url}，模型：{args.model}")
    try:
        response = client.chat.completions.create(
            model=args.model,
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
            extra_body={"thinking": {"type": "disabled"}},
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
