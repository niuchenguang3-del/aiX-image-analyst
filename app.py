import base64
import copy
import io
import json
import re
import uuid
from datetime import datetime, timedelta

import streamlit as st
import openai
from openai import OpenAI
from PIL import Image, UnidentifiedImageError
from streamlit_local_storage import LocalStorage

st.set_page_config(
    page_title="AI 图片数据分析师",
    layout="wide",
    menu_items={"Get Help": None, "Report a Bug": None, "About": None},
)

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_WORK_IMAGES = 5
SECRETS_PLACEHOLDER_PREFIX = "sk-在这里"
STORAGE_KEY = "ai_image_analyst_history"
RETENTION_DAYS = 30
MAX_HISTORY_WORKS = 12
MAX_STORAGE_CHARS = 3_500_000

ZHIPU_BASE = "https://open.bigmodel.cn/api/paas/v4"
DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEEPSEEK_BASE = "https://api.deepseek.com"
ARK_BASE = "https://ark.cn-beijing.volces.com/api/v3"

PROVIDERS = {
    "glm": {"name": "智谱 GLM", "help": "在 https://open.bigmodel.cn 创建"},
    "qwen": {"name": "通义千问", "help": "在阿里云百炼 https://bailian.console.aliyun.com 创建"},
    "deepseek": {"name": "DeepSeek", "help": "在 https://platform.deepseek.com 创建"},
    "doubao": {"name": "豆包（火山方舟）", "help": "在 https://console.volcengine.com/ark 创建"},
}

MODEL_OPTIONS = [
    {"key": "glm4v-flash", "group": "免费", "label": "GLM-4V-Flash（智谱）", "base_url": ZHIPU_BASE, "model": "glm-4v-flash", "provider": "glm", "free": True, "thinking": False},
    {"key": "glm46v-flash", "group": "免费", "label": "GLM-4.6V-Flash（智谱）", "base_url": ZHIPU_BASE, "model": "glm-4.6v-flash", "provider": "glm", "free": True, "thinking": True},
    {"key": "qwen-vl-plus", "group": "付费", "label": "通义千问 Qwen-VL-Plus", "base_url": DASHSCOPE_BASE, "model": "qwen-vl-plus", "provider": "qwen", "free": False, "thinking": False},
    {"key": "qwen-vl-max", "group": "付费", "label": "通义千问 Qwen-VL-Max", "base_url": DASHSCOPE_BASE, "model": "qwen-vl-max", "provider": "qwen", "free": False, "thinking": False},
    {"key": "glm46v", "group": "付费", "label": "GLM-4.6V（智谱）", "base_url": ZHIPU_BASE, "model": "glm-4.6v", "provider": "glm", "free": False, "thinking": True},
    {"key": "deepseek-vision", "group": "付费", "label": "DeepSeek-V4-Flash-Vision-Exp", "base_url": DEEPSEEK_BASE, "model": "deepseek-v4-flash-vision-exp", "provider": "deepseek", "free": False, "thinking": True},
    {"key": "doubao-vision", "group": "付费", "label": "豆包 Doubao-1.5-Vision-Pro", "base_url": ARK_BASE, "model": "doubao-1-5-vision-pro-32k-250115", "provider": "doubao", "free": False, "thinking": False},
]
MODEL_INDEX = {item["key"]: item for item in MODEL_OPTIONS}

CHAT_MODEL_OPTIONS = [
    {"key": "chat-glm4-flash", "group": "免费", "label": "GLM-4-Flash（智谱）", "base_url": ZHIPU_BASE, "model": "glm-4-flash-250414", "provider": "glm", "free": True, "thinking": True},
    {"key": "chat-glm47-flash", "group": "免费", "label": "GLM-4.7-Flash（智谱）", "base_url": ZHIPU_BASE, "model": "glm-4.7-flash", "provider": "glm", "free": True, "thinking": True},
    {"key": "chat-deepseek", "group": "付费", "label": "DeepSeek-V4-Flash", "base_url": DEEPSEEK_BASE, "model": "deepseek-v4-flash", "provider": "deepseek", "free": False, "thinking": True},
    {"key": "chat-qwen", "group": "付费", "label": "通义千问 Qwen-Plus", "base_url": DASHSCOPE_BASE, "model": "qwen-plus", "provider": "qwen", "free": False, "thinking": False},
    {"key": "chat-glm46", "group": "付费", "label": "GLM-4.6（智谱）", "base_url": ZHIPU_BASE, "model": "glm-4.6", "provider": "glm", "free": False, "thinking": True},
    {"key": "chat-doubao", "group": "付费", "label": "豆包 Doubao-Seed", "base_url": ARK_BASE, "model": "doubao-seed-1-6-250615", "provider": "doubao", "free": False, "thinking": False},
]
CHAT_MODEL_INDEX = {item["key"]: item for item in CHAT_MODEL_OPTIONS}
DEFAULT_CHAT_MODEL_KEY = "chat-glm4-flash"

PAGE_NAMES = {"analyze": "图片分析", "settings": "API 设置", "history": "历史工作"}

TYPE_LABELS = {
    "chart": "图表",
    "poster": "海报",
    "sketch": "手绘草图",
    "other": "其他",
}

SYSTEM_PROMPT = """你是一名专业的多模态图片数据分析师。用户会上传图片，请先判断图片属于哪一类，再按对应要求进行分析，最终输出一个 JSON 对象。

图片分类（type 字段，四选一）：
- chart：数据图表（柱状图、折线图、饼图、散点图、数据表格截图等）
- poster：海报/宣传物料（广告海报、活动传单、信息图等）
- sketch：手绘草图（手绘的图表设计、数据可视化草图、白板图等）
- other：无法归入以上三类的普通图片

输出格式：严格返回一个 JSON 对象，不要输出 JSON 之外的任何文字，结构如下：
{
  "type": "chart | poster | sketch | other",
  "title": "给这组图片起一个简短标题",
  "summary": "2-3 句话概括总体结论",
  "analysis": "详细分析内容，使用 Markdown 格式（可用列表、加粗、表格）",
  "code": "仅当图片为手绘草图时填写，否则为空字符串"
}

各类型 analysis 的具体要求：
- chart：先从图中提取数据，用 Markdown 表格呈现（行列清晰）；再给出 2-4 条数据洞察和趋势结论；看不清的数字用估算值并注明"约"。
- poster：用 Markdown 结构化整理：主标题、副标题/口号、关键信息（时间、地点、联系方式等逐条列出）、宣传亮点；最后用 2-3 句点评海报设计。
- sketch：先用文字描述你理解的草图内容（是什么类型的图表、有哪些元素、想表达什么）；再在 code 字段生成一段完整可直接运行的 Python matplotlib 代码实现草图画的可视化。注意：中文字体需设置 plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei'] 以及 plt.rcParams['axes.unicode_minus'] = False；数据用合理的模拟数据；代码中加必要注释。
- other：按一般图片描述方式，说明画面内容、可能用途，若有文字也提取出来。

多图规则：若一次收到多张图片（已按上传顺序编号），请在 analysis 中按编号分节分别分析每一张，最后给出对比或综合结论。"""

CHAT_SYSTEM_PROMPT = """你是「AI 图片数据分析师」的追问助手。用户正在查看一份图片分析报告，会围绕报告内容向你提问。请基于当前报告内容和对话历史，用中文简洁准确地回答；如果问题超出报告范围，如实说明，不要虚构报告里没有的数据。"""


def secret_value(name: str) -> str:
    try:
        return (st.secrets.get(name) or "").strip()
    except Exception:
        return ""


def is_real_key(key: str) -> bool:
    return bool(key) and not key.startswith(SECRETS_PLACEHOLDER_PREFIX)


def get_user_keys() -> dict:
    return st.session_state.setdefault("user_keys", {})


def get_free_key() -> str:
    return secret_value("FREE_GLM_API_KEY")


def resolve_key(model_opt: dict) -> str:
    if model_opt["free"]:
        free_key = get_free_key()
        return free_key if is_real_key(free_key) else ""
    user_keys = get_user_keys()
    key = (user_keys.get(model_opt["provider"]) or "").strip()
    if is_real_key(key):
        return key
    if model_opt["provider"] == "deepseek":
        deployer_key = secret_value("DEEPSEEK_API_KEY")
        if is_real_key(deployer_key):
            return deployer_key
    return ""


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


def compress_for_storage(data: bytes, mime: str) -> str:
    try:
        img = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        return "data:image/jpeg;base64," + base64.b64encode(data).decode("utf-8")
    if mime == "image/gif":
        img.seek(0)
    if img.mode in ("RGBA", "LA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((900, 900))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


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


def build_client(model_opt: dict, key: str) -> OpenAI:
    return OpenAI(api_key=key, base_url=model_opt["base_url"], timeout=120, max_retries=2)


def analyze_images(images, model_opt: dict, key: str):
    content = []
    if len(images) > 1:
        content.append(
            {"type": "text", "text": f"本次共 {len(images)} 张图片，已按上传顺序编号 1-{len(images)}。请分别分析每一张，再给出综合结论。"}
        )
    else:
        content.append({"type": "text", "text": "请分析这张图片。"})
    for img in images:
        data, mime = prepare_image(img["data"], img["mime"])
        b64 = base64.b64encode(data).decode("utf-8")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    kwargs = dict(
        model=model_opt["model"],
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    if model_opt["thinking"]:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    response = build_client(model_opt, key).chat.completions.create(**kwargs)
    raw = response.choices[0].message.content or ""
    return parse_json(raw), raw, response.usage


def chat_completion(model_opt: dict, key: str, history, report_text: str) -> str:
    system = CHAT_SYSTEM_PROMPT
    if report_text:
        system += f"\n\n【当前报告内容】\n{report_text}"
    messages = [{"role": "system", "content": system}]
    messages += history[-12:]
    kwargs = dict(model=model_opt["model"], messages=messages, temperature=0.3, max_tokens=2048)
    if model_opt["thinking"]:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    response = build_client(model_opt, key).chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def build_report(result: dict) -> str:
    lines = [
        f"# {result.get('title', '图片分析报告')}",
        "",
        f"类型：{TYPE_LABELS.get(result.get('type'), '其他')}",
        "",
        f"分析模型：{result.get('model', '未知')}",
        "",
        str(result.get("summary", "")).strip(),
        "",
        str(result.get("analysis", "")).strip(),
    ]
    code = (result.get("code") or "").strip()
    if code:
        lines += ["", "## 可视化代码", "", "```python", code, "```"]
    return "\n".join(lines)


def markdown_to_text(md: str) -> str:
    lines = []
    for line in md.splitlines():
        s = line.strip()
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = re.sub(r"^>\s?", "", s)
        s = s.replace("**", "").replace("`", "")
        if s.startswith("- "):
            s = "· " + s[2:]
        lines.append(s)
    return "\n".join(lines)


def render_result(result: dict):
    rtype = result.get("type", "other")
    label = TYPE_LABELS.get(rtype, TYPE_LABELS["other"])
    st.subheader(f"{label} · {result.get('title', '分析结果')}")
    if result.get("model"):
        st.caption(f"分析模型：{result['model']}")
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
        st.error("API Key 无效或未授权，请到「API 设置」页检查该平台的 Key。")
    elif isinstance(exc, openai.RateLimitError):
        st.error("请求过于频繁或余额不足，请稍后再试。")
    elif isinstance(exc, openai.APIConnectionError) or isinstance(exc, openai.APITimeoutError):
        st.error("网络连接失败，请检查网络后重试。")
    elif isinstance(exc, openai.BadRequestError):
        st.error(f"请求被拒绝：{exc}")
    else:
        st.error(f"分析失败：{exc}")


CN_DIGITS = "零一二三四五六七八九"


def cn_number(n: int) -> str:
    if n <= 0:
        return "零"
    if n < 10:
        return CN_DIGITS[n]
    if n == 10:
        return "十"
    if n < 20:
        return "十" + CN_DIGITS[n % 10]
    if n < 100:
        tens, ones = divmod(n, 10)
        return CN_DIGITS[tens] + "十" + (CN_DIGITS[ones] if ones else "")
    return str(n)


def fmt_dt(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%Y年%m月%d日 %H时%M分")
    except Exception:
        return iso


def new_workspace(name: str, model_key: str) -> dict:
    return {
        "id": uuid.uuid4().hex,
        "name": name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_key": model_key,
        "images": [],
        "reports": [],
        "chat": [],
    }


def work_to_storage(work: dict) -> dict:
    return {
        "id": work["id"],
        "name": work["name"],
        "created_at": work["created_at"],
        "model_key": work["model_key"],
        "images": [
            {
                "id": i["id"],
                "name": i["name"],
                "mime": "image/jpeg",
                "data_uri": compress_for_storage(i["data"], i["mime"]),
            }
            for i in work["images"]
        ],
        "reports": [
            {
                "name": r["name"],
                "image_ids": r["image_ids"],
                "result": r["result"],
                "usage": r.get("usage"),
                "model": r.get("model"),
                "time": r.get("time"),
            }
            for r in work["reports"]
        ],
        "chat": work["chat"],
    }


def work_from_storage(stored: dict) -> dict:
    work = dict(stored)
    images = []
    for i in stored.get("images", []):
        uri = i.get("data_uri", "")
        try:
            raw = base64.b64decode(uri.split(",", 1)[1])
        except Exception:
            raw = b""
        images.append({"id": i["id"], "name": i["name"], "mime": i.get("mime", "image/jpeg"), "data": raw})
    work["images"] = images
    work.setdefault("reports", [])
    work.setdefault("chat", [])
    return work


def prune_history(works):
    cutoff = datetime.now() - timedelta(days=RETENTION_DAYS)
    kept = []
    for w in works:
        try:
            created = datetime.fromisoformat(w["created_at"])
            if created < cutoff:
                continue
        except Exception:
            pass
        kept.append(w)
    kept.sort(key=lambda w: w.get("created_at", ""), reverse=True)
    return kept[:MAX_HISTORY_WORKS]


def storage_enabled() -> bool:
    return not st.session_state.get("_disable_storage", False)


def ensure_history_loaded():
    if st.session_state.get("history_loaded"):
        return
    if not storage_enabled():
        st.session_state.setdefault("history_works", [])
        st.session_state["history_loaded"] = True
        return
    attempts = st.session_state.get("ls_attempts", 0)
    raw = None
    try:
        raw = LocalStorage().getItem(STORAGE_KEY)
    except Exception:
        raw = None
    attempts += 1
    st.session_state["ls_attempts"] = attempts
    if raw is not None:
        try:
            payload = json.loads(raw) if isinstance(raw, str) else raw
            works = [work_from_storage(w) for w in payload.get("works", [])]
            if not st.session_state.get("history_works"):
                st.session_state["history_works"] = prune_history(works)
        except Exception:
            pass
        st.session_state["history_loaded"] = True
    elif attempts >= 5:
        st.session_state.setdefault("history_works", [])
        st.session_state["history_loaded"] = True


def save_history(works) -> tuple:
    works = prune_history(works)
    st.session_state["history_works"] = works
    if not storage_enabled():
        return True, len(works)
    payload = {"version": 1, "works": [work_to_storage(w) for w in works]}
    text = json.dumps(payload, ensure_ascii=False)
    while len(text) > MAX_STORAGE_CHARS and works:
        removed = False
        for w in sorted(works, key=lambda x: x["created_at"]):
            if w["images"]:
                w["images"] = []
                removed = True
                break
        if not removed:
            works = works[1:]
        payload = {"version": 1, "works": [work_to_storage(w) for w in works]}
        text = json.dumps(payload, ensure_ascii=False)
    try:
        LocalStorage().setItem(STORAGE_KEY, text)
        return True, len(works)
    except Exception:
        return False, len(works)


def upsert_history(work: dict) -> tuple:
    history = list(st.session_state.get("history_works", []))
    for index, item in enumerate(history):
        if item["id"] == work["id"]:
            history[index] = work
            break
    else:
        history.append(work)
    return save_history(history)


def build_work_document(work: dict, fmt: str) -> str:
    lines = [f"# {work['name']}", "", f"创建时间：{fmt_dt(work['created_at'])}", ""]
    reports = work.get("reports", [])
    for r in reports:
        lines.append(f"## {r['name']}")
        lines.append("")
        lines.append(build_report(r["result"]))
        lines.append("")
    if not reports:
        lines.append("（本工作暂无报告）")
    doc = "\n".join(lines)
    if fmt == "TXT":
        doc = markdown_to_text(doc)
    return doc


def current_report_index_valid(ws: dict) -> int:
    reports = ws["reports"]
    if not reports:
        return 0
    idx = st.session_state.get("current_report_index", 0)
    return min(max(idx, 0), len(reports) - 1)


@st.dialog("开始工作")
def start_work_dialog():
    name = st.text_input("工作名称", placeholder="留空则自动命名")
    model_key = st.selectbox(
        "选择分析模型（开始后不可更换）",
        options=[m["key"] for m in MODEL_OPTIONS],
        index=0,
        format_func=lambda k: f"[{MODEL_INDEX[k]['group']}] {MODEL_INDEX[k]['label']}",
    )
    if st.button("开始", type="primary", use_container_width=True):
        work_name = name.strip() or f"工作-{datetime.now().strftime('%m%d%H%M')}"
        st.session_state["workspace"] = new_workspace(work_name, model_key)
        st.session_state["current_report_index"] = 0
        st.rerun()


@st.dialog("结束工作")
def end_work_dialog():
    ws = st.session_state.get("workspace")
    if not ws:
        st.rerun()
    st.write(f"即将结束工作「{ws['name']}」")
    st.caption(f"图片 {len(ws['images'])} 张 · 报告 {len(ws['reports'])} 份 · 对话 {len(ws['chat'])} 轮")
    st.caption("结束后工作将存入历史，历史工作仅保存最近 30 天，到期自动删除。")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("确认结束", type="primary", use_container_width=True):
            st.session_state["pending_end_work"] = True
            st.rerun()
    with c2:
        if st.button("取消", use_container_width=True):
            st.rerun()


@st.dialog("下载分析报告")
def download_dialog(work_id: str):
    history = st.session_state.get("history_works", [])
    work = next((w for w in history if w["id"] == work_id), None)
    if not work:
        st.write("工作不存在")
        return
    fmt = st.radio("选择格式", ["TXT", "MD"], horizontal=True)
    doc = build_work_document(work, fmt)
    st.download_button(
        f"下载 {fmt} 文件",
        doc.encode("utf-8"),
        file_name=f"{work['name']}-分析报告.{fmt.lower()}",
        mime="text/plain" if fmt == "TXT" else "text/markdown",
    )
    st.caption(f"共 {len(work['reports'])} 份报告（{work['name']}）")


def make_thumb(data: bytes, mime: str, max_size: int = 320) -> bytes:
    try:
        img = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        return data
    if mime == "image/gif":
        img.seek(0)
    if img.mode in ("RGBA", "LA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def add_images(ws: dict, uploaded_files):
    existing = {(i["name"], len(i["data"])) for i in ws["images"]}
    added = 0
    for uf in uploaded_files:
        if (uf.name, uf.size) in existing:
            continue
        if len(ws["images"]) >= MAX_WORK_IMAGES:
            st.toast(f"最多上传 {MAX_WORK_IMAGES} 张图片，多余图片已忽略")
            break
        raw = uf.getvalue()
        ws["images"].append(
            {
                "id": uuid.uuid4().hex,
                "name": uf.name,
                "mime": uf.type or "image/jpeg",
                "data": raw,
                "thumb": make_thumb(raw, uf.type or "image/jpeg"),
            }
        )
        existing.add((uf.name, uf.size))
        added += 1
    if added:
        st.toast(f"已添加 {added} 张图片")


def pending_images(ws: dict):
    used = set()
    for r in ws["reports"]:
        used.update(r["image_ids"])
    return [i for i in ws["images"] if i["id"] not in used]


def generate_report(ws: dict):
    model_opt = MODEL_INDEX[ws["model_key"]]
    key = resolve_key(model_opt)
    if not key:
        if model_opt["free"]:
            st.error("免费模型未配置：请在 .streamlit/secrets.toml 填入 FREE_GLM_API_KEY（部署到 Cloud 时在 Secrets 面板配置）。")
        else:
            st.error(f"请先到「API 设置」页填入 {PROVIDERS[model_opt['provider']]['name']} 的 API Key。")
        return
    pending = pending_images(ws)
    if not pending:
        st.warning("没有新图片可分析，请先上传图片。")
        return
    with st.spinner(f"正在使用 {model_opt['label']} 分析 {len(pending)} 张图片，请稍候……"):
        try:
            result, raw, usage = analyze_images(pending, model_opt, key)
        except Exception as exc:
            show_api_error(exc)
            return
    if result is None:
        st.warning("模型未按 JSON 格式返回，以下为原文：")
        st.markdown(raw)
        return
    result["model"] = model_opt["label"]
    report = {
        "name": f"第{cn_number(len(ws['reports']) + 1)}份报告",
        "image_ids": [i["id"] for i in pending],
        "result": result,
        "usage": {
            "total": usage.total_tokens,
            "prompt": usage.prompt_tokens,
            "completion": usage.completion_tokens,
        } if usage else None,
        "model": model_opt["label"],
        "time": datetime.now().strftime("%H:%M:%S"),
    }
    ws["reports"].append(report)
    st.session_state["current_report_index"] = len(ws["reports"]) - 1
    st.toast(f"已生成「{report['name']}」")
    st.rerun()


NAV_CSS = """<style>
[data-testid="stSidebar"] .stButton { margin: 3px 0; }
[data-testid="stSidebar"] button {
    width: 100%;
    border: none;
    border-radius: 10px;
    text-align: left;
    padding: 10px 16px;
    font-size: 16px;
    font-weight: 500;
}
[data-testid="stSidebar"] button:hover {
    background-color: #e6e8eb;
    color: #1f2328;
}
[data-testid="stSidebar"] button:focus:not(:active) {
    box-shadow: none;
    border: none;
}
[data-testid="stSidebar"] button[kind="primary"] {
    background-color: #dfe2e8;
    color: #111418;
}
[data-testid="stSidebar"] button[kind="primary"]:hover {
    background-color: #d4d8df;
    color: #111418;
}
</style>"""

CHAT_CSS = """<style>
[data-testid="stTextArea"] textarea {
    border-radius: 12px;
    border: 1px solid #d9dde3;
    padding: 10px 14px;
    font-size: 15px;
    line-height: 1.5;
    background-color: #ffffff;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: #6b7bff;
    box-shadow: 0 0 0 3px rgba(107, 123, 255, 0.15);
    outline: none;
}
</style>"""


def render_sidebar_common():
    with st.sidebar:
        st.markdown(NAV_CSS, unsafe_allow_html=True)
        current = st.session_state.get("nav_page", "analyze")
        if current not in PAGE_NAMES:
            current = "analyze"
        for key, label in PAGE_NAMES.items():
            if st.button(
                label,
                key=f"nav_btn_{key}",
                type="primary" if key == current else "secondary",
                use_container_width=True,
            ):
                st.session_state["nav_page"] = key
                st.rerun()
        st.divider()
        st.markdown(
            "**支持的分析类型**\n\n"
            "- 图表：提取数据 + 生成结论\n"
            "- 海报：关键信息结构化整理\n"
            "- 手绘草图：生成 matplotlib 可视化代码\n"
            "- 其他：通用图片描述"
        )
        st.divider()
        ws = st.session_state.get("workspace")
        if ws:
            st.caption(f"当前工作：{ws['name']}")
        else:
            st.caption("当前没有进行中的工作")


def render_report_panel(ws: dict):
    reports = ws["reports"]
    if not reports:
        st.info("尚未生成报告。上传图片后点击左侧「生成报告」。")
    else:
        idx = current_report_index_valid(ws)
        sel = st.selectbox(
            "选择报告",
            options=range(len(reports)),
            index=idx,
            format_func=lambda i: reports[i]["name"],
        )
        if sel != idx:
            st.session_state["current_report_index"] = sel
            idx = sel
        report = reports[idx]
        render_result(report["result"])
        if report.get("usage"):
            st.caption(f"生成时间：{report['time']} · 包含 {len(report['image_ids'])} 张图片 · token {report['usage']['total']}")
    st.divider()
    for msg in ws["chat"]:
        if msg["role"] == "user":
            st.markdown(f"**你：** {msg['content']}")
        else:
            st.markdown(msg["content"])
    st.markdown(CHAT_CSS, unsafe_allow_html=True)
    chat_seq = st.session_state.get("chat_input_seq", 0)
    question = st.text_area(
        "输入追问内容",
        key=f"chat_input_{chat_seq}",
        placeholder="追问报告相关问题…",
        height=80,
        label_visibility="collapsed",
    )
    q_cols = st.columns([2.6, 1], vertical_alignment="bottom")
    with q_cols[0]:
        chat_key = st.selectbox(
            "对话模型",
            options=[m["key"] for m in CHAT_MODEL_OPTIONS],
            index=0,
            format_func=lambda k: f"[{CHAT_MODEL_INDEX[k]['group']}] {CHAT_MODEL_INDEX[k]['label']}",
            key="chat_model_select",
        )
    with q_cols[1]:
        send_clicked = st.button("发送", key="send_chat", type="primary", use_container_width=True)
    inject_chat_js()
    if send_clicked:
        text = (question or "").strip()
        if not text:
            st.warning("请输入追问内容")
            return
        model_opt = CHAT_MODEL_INDEX[chat_key]
        key = resolve_key(model_opt)
        if not key:
            if model_opt["free"]:
                st.error("免费对话模型未配置（部署者需配置智谱 Key）。")
            else:
                st.error(f"请先到「API 设置」页填入 {PROVIDERS[model_opt['provider']]['name']} 的 API Key。")
            return
        ws["chat"].append({"role": "user", "content": text})
        report_text = ""
        if ws["reports"]:
            idx = current_report_index_valid(ws)
            report_text = build_report(ws["reports"][idx]["result"])
        with st.spinner("正在生成回答……"):
            try:
                reply = chat_completion(model_opt, key, ws["chat"], report_text)
            except Exception as exc:
                show_api_error(exc)
                return
        ws["chat"].append({"role": "assistant", "content": reply})
        st.session_state["chat_input_seq"] = chat_seq + 1
        st.rerun()


def inject_chat_js():
    js_html = """
<script>
(function () {
  var parentDoc = window.parent.document;
  var attachedTa = null;
  function attach() {
    var ta = parentDoc.querySelector('[data-testid="stTextArea"] textarea');
    var buttons = parentDoc.querySelectorAll('button');
    var btn = null;
    for (var i = 0; i < buttons.length; i++) {
      if (buttons[i].textContent.trim() === '发送') { btn = buttons[i]; break; }
    }
    if (!ta || !btn || attachedTa === ta) return;
    attachedTa = ta;
    ta.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        btn.click();
      }
    });
  }
  setInterval(attach, 600);
})();
</script>
"""
    try:
        st.iframe(js_html, height=1)
    except AttributeError:
        st.components.v1.html(js_html, height=0)


def render_workspace(ws: dict):
    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.subheader(ws["name"])
        st.caption(f"创建时间：{fmt_dt(ws['created_at'])}")
    with top_right:
        if st.button("结束工作", key="end_work", use_container_width=True):
            end_work_dialog()

    left, right = st.columns([1, 1.3], gap="medium")

    with left:
        model_opt = MODEL_INDEX[ws["model_key"]]
        st.info(f"分析模型已锁定：{model_opt['label']}")
        upload_seq = st.session_state.get("upload_seq", 0)
        uploaded = st.file_uploader(
            f"上传图片（支持多图，最多上传 {MAX_WORK_IMAGES} 张，可分批次上传或一次性上传）",
            type=["jpg", "jpeg", "png", "webp", "gif"],
            accept_multiple_files=True,
            key=f"img_uploader_{upload_seq}",
        )
        if uploaded:
            add_images(ws, uploaded)
            st.session_state["upload_seq"] = upload_seq + 1
            st.rerun()
        if ws["images"]:
            st.markdown(f"已上传 {len(ws['images'])} / {MAX_WORK_IMAGES} 张")
            grid = st.columns(3)
            for index, img in enumerate(list(ws["images"])):
                with grid[index % 3]:
                    st.image(img.get("thumb") or img["data"], width=160)
                    st.caption(f"{img['name'][:10]} · {len(img['data']) // 1024}KB")
                    if st.button("删除", key=f"delimg_{img['id']}"):
                        ws["images"] = [i for i in ws["images"] if i["id"] != img["id"]]
                        st.rerun()
        else:
            st.caption("尚未上传图片")
        pending = len(pending_images(ws))
        if pending:
            st.caption(f"待分析图片：{pending} 张")
        elif ws["images"]:
            st.caption("所有图片均已生成报告")
        if not resolve_key(model_opt):
            if model_opt["free"]:
                st.warning("当前分析模型未配置 Key，无法生成报告。请在 .streamlit/secrets.toml（部署：Cloud Secrets 面板）填入 FREE_GLM_API_KEY。")
            else:
                st.warning(f"当前分析模型未配置 Key，无法生成报告。请到「API 设置」页填入 {PROVIDERS[model_opt['provider']]['name']} 的 API Key。")
        if st.button("生成报告", type="primary", use_container_width=True):
            generate_report(ws)

    with right:
        render_report_panel(ws)


def page_analyze():
    st.title("AI 图片数据分析师")
    st.caption("上传图片，AI 自动分析：图表提取数据与结论，海报结构化整理，手绘草图生成可视化代码")

    ws = st.session_state.get("workspace")
    if ws is not None and st.session_state.get("pending_end_work", False):
        st.session_state["pending_end_work"] = False
        work = ws
        st.session_state["workspace"] = None
        st.session_state["current_report_index"] = 0
        ok = False
        history_count = 0
        try:
            ok, history_count = upsert_history(work)
        except Exception:
            ok = False
        if ok:
            st.toast(f"工作已存入历史（共 {history_count} 个历史工作）")
        else:
            st.toast("工作已结束，但浏览器历史存储不可用")
        ws = None

    if ws is None:
        st.session_state["pending_end_work"] = False
        st.info("点击「开始工作」创建本次工作，之后才能上传图片、选择模型、生成报告。")
        if st.button("开始工作", type="primary"):
            start_work_dialog()
        st.write("开始工作后，上传图片与生成报告等功能即可使用。")
    else:
        render_workspace(ws)


def key_widget(provider_id: str):
    provider = PROVIDERS[provider_id]
    user_keys = get_user_keys()
    with st.expander(provider["name"], expanded=False):
        saved = (user_keys.get(provider_id) or "").strip()
        if is_real_key(saved):
            preview = f"{saved[:6]}****{saved[-4:]}" if len(saved) > 12 else "已保存"
            st.success(f"API Key 已保存（{preview}）")
            if st.button("清除 Key", key=f"clear_{provider_id}", use_container_width=True):
                user_keys.pop(provider_id, None)
                st.rerun()
        else:
            if provider_id == "glm":
                st.caption("免费版 GLM（4V-Flash / 4.6V-Flash）由部署者配置、无需填写；此 Key 用于付费版 GLM-4.6V。")
            if provider_id == "deepseek" and is_real_key(secret_value("DEEPSEEK_API_KEY")):
                st.info("部署者已配置默认 Key，可不填；填写自己的 Key 后优先生效。")
            key_input = st.text_input(
                f"{provider['name']} API Key",
                type="password",
                value="",
                key=f"input_{provider_id}",
                help=provider["help"] + "。Key 仅保存在当前会话内存中。",
            )
            if st.button("保存 Key", key=f"save_{provider_id}", type="primary", use_container_width=True):
                entered = key_input.strip()
                if not entered:
                    st.error("请先输入 API Key")
                elif entered.startswith(SECRETS_PLACEHOLDER_PREFIX):
                    st.error("请填入真实 Key（当前内容为占位符）")
                else:
                    user_keys[provider_id] = entered
                    st.rerun()


def page_settings():
    st.title("API 设置")
    st.caption("免费模型由部署者配置、无需填写；付费模型填写你自己的 API Key，仅保存在当前会话中。")

    if is_real_key(get_free_key()):
        st.success("免费模型（GLM-4V-Flash / GLM-4.6V-Flash）可用，已由部署者配置。")
    else:
        st.warning("免费模型尚未配置：部署者需在 Streamlit Cloud Secrets 或 .streamlit/secrets.toml 中添加 FREE_GLM_API_KEY。")

    st.divider()
    st.subheader("付费模型")
    for provider_id in ["qwen", "glm", "deepseek", "doubao"]:
        key_widget(provider_id)
    st.caption("保存后返回「图片分析」页，开始工作时选择对应模型即可使用。")


def open_work(work_id: str):
    history = st.session_state.get("history_works", [])
    for w in history:
        if w["id"] == work_id:
            st.session_state["pending_end_work"] = False
            st.session_state["workspace"] = copy.deepcopy(w)
            st.session_state["current_report_index"] = len(w["reports"]) - 1 if w["reports"] else 0
            st.session_state["nav_page"] = "analyze"
            st.rerun()


def page_history():
    st.title("历史工作")
    st.info(f"历史工作仅保存最近 {RETENTION_DAYS} 天，到期自动删除。历史保存在当前浏览器中。")
    ensure_history_loaded()
    history = st.session_state.get("history_works", [])
    if not history:
        st.write("暂无历史工作。")
        return
    for w in history:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([1.8, 1.4, 0.8, 0.5])
            with c1:
                st.markdown(f"**{w['name']}**")
                st.caption(f"图片 {len(w['images'])} 张 · 报告 {len(w['reports'])} 份")
            with c2:
                st.write(fmt_dt(w["created_at"]))
            with c3:
                if st.button("下载分析报告", key=f"dl_{w['id']}", use_container_width=True):
                    download_dialog(w["id"])
            with c4:
                if st.button("打开", key=f"open_{w['id']}", use_container_width=True):
                    open_work(w["id"])


def main():
    render_sidebar_common()
    page = st.session_state.get("nav_page", "analyze")
    if page == "settings":
        page_settings()
    elif page == "history":
        page_history()
    else:
        page_analyze()


if __name__ == "__main__":
    main()
