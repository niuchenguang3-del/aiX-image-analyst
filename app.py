import base64
import io
import json
from datetime import datetime

import streamlit as st
import openai
from openai import OpenAI
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="AI 图片数据分析师",
    layout="wide",
    menu_items={"Get Help": None, "Report a Bug": None, "About": None},
)

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash-vision-exp"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
SECRETS_PLACEHOLDER_PREFIX = "sk-在这里"

TYPE_LABELS = {
    "chart": "图表",
    "poster": "海报",
    "sketch": "手绘草图",
    "other": "其他",
}

SYSTEM_PROMPT = """你是一名专业的多模态图片数据分析师。用户会上传一张图片，请先判断图片属于哪一类，再按对应要求进行分析，最终输出一个 JSON 对象。

图片分类（type 字段，四选一）：
- chart：数据图表（柱状图、折线图、饼图、散点图、数据表格截图等）
- poster：海报/宣传物料（广告海报、活动传单、信息图等）
- sketch：手绘草图（手绘的图表设计、数据可视化草图、白板图等）
- other：无法归入以上三类的普通图片

输出格式：严格返回一个 JSON 对象，不要输出 JSON 之外的任何文字，结构如下：
{
  "type": "chart | poster | sketch | other",
  "title": "给这张图片起一个简短标题",
  "summary": "2-3 句话概括总体结论",
  "analysis": "详细分析内容，使用 Markdown 格式（可用列表、加粗、表格）",
  "code": "仅当 type 为 sketch 时填写，否则为空字符串"
}

各类型 analysis 的具体要求：
- chart：先从图中提取数据，用 Markdown 表格呈现（行列清晰）；再给出 2-4 条数据洞察和趋势结论；看不清的数字用估算值并注明"约"。
- poster：用 Markdown 结构化整理：主标题、副标题/口号、关键信息（时间、地点、联系方式等逐条列出）、宣传亮点；最后用 2-3 句点评海报设计。
- sketch：先用文字描述你理解的草图内容（是什么类型的图表、有哪些元素、想表达什么）；再在 code 字段生成一段完整可直接运行的 Python matplotlib 代码实现草图画的可视化。注意：中文字体需设置 plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei'] 以及 plt.rcParams['axes.unicode_minus'] = False；数据用合理的模拟数据；代码中加必要注释。
- other：按一般图片描述方式，说明画面内容、可能用途，若有文字也提取出来。"""


def get_api_key() -> str:
    key = ""
    try:
        key = (st.secrets.get("DEEPSEEK_API_KEY") or "").strip()
    except Exception:
        key = ""
    if key and not key.startswith(SECRETS_PLACEHOLDER_PREFIX):
        return key
    return st.session_state.get("api_key_input", "").strip()


def get_base_url() -> str:
    try:
        return (st.secrets.get("BASE_URL") or DEFAULT_BASE_URL).strip()
    except Exception:
        return DEFAULT_BASE_URL


def get_model() -> str:
    try:
        return (st.secrets.get("MODEL") or DEFAULT_MODEL).strip()
    except Exception:
        return DEFAULT_MODEL


def prepare_image(data: bytes, mime: str):
    if len(data) <= MAX_IMAGE_BYTES:
        return data, mime
    try:
        img = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise ValueError("无法识别的图片格式")
    if mime == "image/gif":
        img.seek(0)
    if img.mode in ("RGBA", "LA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((1600, 1600))
    quality = 85
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    while buf.tell() > MAX_IMAGE_BYTES and quality > 40:
        quality -= 15
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), "image/jpeg"


def get_client() -> OpenAI:
    key = get_api_key()
    if not key:
        st.error("请先在左侧边栏填写 API Key")
        st.stop()
    return OpenAI(api_key=key, base_url=get_base_url(), timeout=120, max_retries=2)


def parse_json(content: str):
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        return None


def analyze_image(data: bytes, mime: str):
    data, mime = prepare_image(data, mime)
    b64 = base64.b64encode(data).decode("utf-8")
    client = get_client()
    response = client.chat.completions.create(
        model=get_model(),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请分析这张图片。"},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            },
        ],
        response_format={"type": "json_object"},
        extra_body={"thinking": {"type": "disabled"}},
        temperature=0.2,
        max_tokens=4096,
    )
    raw = response.choices[0].message.content or ""
    usage = response.usage
    return parse_json(raw), raw, usage


def build_report(result: dict) -> str:
    lines = [
        f"# {result.get('title', '图片分析报告')}",
        "",
        f"类型：{TYPE_LABELS.get(result.get('type'), '其他')}",
        "",
        str(result.get("summary", "")).strip(),
        "",
        str(result.get("analysis", "")).strip(),
    ]
    code = (result.get("code") or "").strip()
    if code:
        lines += ["", "## 可视化代码", "", "```python", code, "```"]
    return "\n".join(lines)


def render_result(result: dict):
    rtype = result.get("type", "other")
    label = TYPE_LABELS.get(rtype, TYPE_LABELS["other"])
    st.subheader(f"{label} · {result.get('title', '分析结果')}")
    summary = str(result.get("summary", "")).strip()
    if summary:
        st.markdown(f"> {summary}")
    analysis = str(result.get("analysis", "")).strip()
    if analysis:
        st.markdown("### 详细分析")
        st.markdown(analysis)
    code = (result.get("code") or "").strip()
    if code:
        st.markdown("### 生成的可视化代码")
        st.code(code, language="python")
        st.download_button(
            "下载代码 (.py)",
            code.encode("utf-8"),
            file_name="visualization.py",
            mime="text/x-python",
        )
    st.download_button(
        "下载完整报告 (.md)",
        build_report(result).encode("utf-8"),
        file_name="analysis_report.md",
        mime="text/markdown",
    )


def show_api_error(exc: Exception):
    if isinstance(exc, openai.AuthenticationError):
        st.error("API Key 无效或未授权，请检查 Key（platform.deepseek.com 的 API Keys 页面）。")
    elif isinstance(exc, openai.RateLimitError):
        st.error("请求过于频繁或余额不足，请稍后再试。")
    elif isinstance(exc, openai.APIConnectionError) or isinstance(exc, openai.APITimeoutError):
        st.error("网络连接失败，请检查网络后重试。")
    elif isinstance(exc, openai.BadRequestError):
        st.error(f"请求被拒绝：{exc}")
    else:
        st.error(f"分析失败：{exc}")


def render_sidebar():
    with st.sidebar:
        st.header("配置")
        try:
            secret_key = (st.secrets.get("DEEPSEEK_API_KEY") or "").strip()
        except Exception:
            secret_key = ""
        saved_key = st.session_state.get("api_key_input", "").strip()
        if secret_key and not secret_key.startswith(SECRETS_PLACEHOLDER_PREFIX):
            st.success(f"已从 secrets 读取 API Key\n\n模型：{get_model()}")
        elif saved_key:
            preview = f"{saved_key[:6]}****{saved_key[-4:]}" if len(saved_key) > 12 else "已保存"
            st.success(f"API Key 已保存（{preview}）")
            if st.button("清除 Key", use_container_width=True, key="clear_key"):
                st.session_state.pop("api_key_input", None)
                st.rerun()
        else:
            key_input = st.text_input(
                "DeepSeek API Key",
                type="password",
                value="",
                help="在 https://platform.deepseek.com/api_keys 创建。Key 仅保存在本会话内存中。",
            )
            if st.button("保存 Key", type="primary", use_container_width=True, key="save_key"):
                entered = key_input.strip()
                if not entered:
                    st.error("请先输入 API Key")
                elif entered.startswith(SECRETS_PLACEHOLDER_PREFIX):
                    st.error("请填入真实 Key（当前内容为占位符）")
                else:
                    st.session_state["api_key_input"] = entered
                    st.rerun()
            st.caption("保存后页面自动刷新；"
                       "或写入 .streamlit/secrets.toml / Streamlit Cloud Secrets 面板")
        st.divider()
        st.markdown(
            "**支持的分析类型**\n\n"
            "- 图表：提取数据 + 生成结论\n"
            "- 海报：关键信息结构化整理\n"
            "- 手绘草图：生成 matplotlib 可视化代码\n"
            "- 其他：通用图片描述"
        )
        st.divider()
        st.caption(f"模型：{get_model()} | 接口：{get_base_url()}")
        history = st.session_state.get("history", [])
        if history:
            with st.expander(f"历史记录（{len(history)}）"):
                for index, item in enumerate(reversed(history)):
                    rtype = item.get("type", "other")
                    label = f"{TYPE_LABELS.get(rtype, '其他')} · {item.get('title', '')[:16]} · {item.get('time', '')}"
                    if st.button(label, key=f"hist_{len(history) - 1 - index}", use_container_width=True):
                        st.session_state["selected_result"] = item
                if st.button("清空历史", use_container_width=True):
                    st.session_state["history"] = []
                    st.session_state.pop("selected_result", None)
                    st.rerun()


def main():
    st.title("AI 图片数据分析师")
    st.caption("上传图片，AI 自动分析：图表提取数据与结论，海报结构化整理，手绘草图生成可视化代码")

    render_sidebar()

    uploaded = st.file_uploader(
        "拖拽或点击上传图片（支持 JPG / PNG / WebP / GIF）",
        type=["jpg", "jpeg", "png", "webp", "gif"],
    )

    if uploaded is not None:
        left, right = st.columns([1, 1.6])
        with left:
            st.image(uploaded, caption=uploaded.name, use_container_width=True)
            st.caption(f"文件大小：{uploaded.size / 1024:.0f} KB | 类型：{uploaded.type}")
        with right:
            if st.button("开始分析", type="primary", use_container_width=True):
                with st.spinner("AI 正在分析图片，请稍候……"):
                    try:
                        result, raw, usage = analyze_image(uploaded.getvalue(), uploaded.type)
                    except Exception as exc:
                        show_api_error(exc)
                    else:
                        if result is None:
                            st.warning("模型未按 JSON 格式返回，以下为原文：")
                            st.markdown(raw)
                        else:
                            result["time"] = datetime.now().strftime("%H:%M:%S")
                            st.session_state.setdefault("history", []).append(result)
                            render_result(result)
                        if usage:
                            st.caption(
                                f"本次消耗 {usage.total_tokens} tokens"
                                f"（输入 {usage.prompt_tokens} / 输出 {usage.completion_tokens}）"
                            )

    if st.session_state.get("selected_result"):
        st.divider()
        st.markdown("#### 历史记录详情")
        render_result(st.session_state["selected_result"])


if __name__ == "__main__":
    main()
