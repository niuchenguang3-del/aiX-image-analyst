# AI 图片数据分析师

一个基于 Streamlit 的多模态图片分析工具。以「工作」为单位组织分析任务：上传图片（最多 5 张，可分批次）、AI 生成报告（图表/海报/手绘草图智能分类），支持报告追问对话与多模型切换。

## 功能

| 图片类型 | 输出内容 |
| --- | --- |
| 数据图表 | 提取数据（Markdown 表格）+ 数据洞察与结论 |
| 海报 / 宣传图 | 标题、关键信息、宣传亮点结构化整理 + 设计点评 |
| 手绘草图 | 理解草图内容 + 生成可运行的 matplotlib 可视化代码 |
| 其他图片 | 通用画面描述与文字提取 |

### 工作流

- **开始工作**：弹窗为工作命名并选择分析模型（工作内模型锁定，不可更换）
- **上传图片**：支持多图，最多 5 张，可分批次或一次性上传，可单张删除
- **生成报告**：每次点击分析"新上传的图片"并生成一份独立报告，自动命名为"第一份报告""第二份报告"……不设上限
- **追问**：报告面板下方对话框可对当前报告提问（上下文 = 当前报告 + 全部对话历史），对话模型可随时切换
- **结束工作**：确认后图片、报告、对话整体存入历史，页面复位
- **历史工作**：按创建时间从新到旧排列，可下载全部报告的合并文件（TXT / MD 任选）、可打开恢复继续编辑；**历史仅保存最近 30 天，到期自动删除**

## 支持的模型

**分析模型（视觉）**

| 档位 | 模型 | Key 来源 |
| --- | --- | --- |
| 免费（默认） | GLM-4V-Flash、GLM-4.6V-Flash | 部署者配置 |
| 付费 | 千问 Qwen-VL-Plus / Max、GLM-4.6V、DeepSeek-V4-Flash-Vision-Exp、豆包 Doubao-1.5-Vision-Pro | 用户自填 |

**对话模型（追问，文本）**

| 档位 | 模型 | Key 来源 |
| --- | --- | --- |
| 免费（默认） | GLM-4-Flash、GLM-4.7-Flash | 部署者配置 |
| 付费 | DeepSeek-V4-Flash、千问 Qwen-Plus、GLM-4.6、豆包 Doubao-Seed | 用户自填 |

## 本地运行

1. 安装依赖：

   ```
   pip install -r requirements.txt
   ```

2. 配置 Key：编辑 `.streamlit/secrets.toml`，填入 `FREE_GLM_API_KEY`（免费模型必需，在 https://open.bigmodel.cn 创建，免费模型调用不收费）

3. 启动应用：

   ```
   streamlit run app.py
   ```

## 先测试 API 连通性（推荐）

```
python test_api.py 你的图片路径.jpg --provider zhipu
```

可选 `--provider`：zhipu / qwen / deepseek / doubao（默认 deepseek）。

## 部署到 Streamlit Cloud

1. 把本文件夹推送到 GitHub 公开仓库。
2. 打开 https://share.streamlit.io ，用 GitHub 账号登录，New app 选择仓库和主文件 `app.py`。
3. 在应用设置页的 Secrets 面板填入（TOML 格式）：

   ```
   FREE_GLM_API_KEY = "你的智谱key"
   DEEPSEEK_API_KEY = "你的DeepSeek key（可选）"
   ```

4. Deploy，获得公开链接。访客打开即可用免费模型，无需填任何 Key。

## 注意事项

- Key 不要提交到 GitHub（`.streamlit/secrets.toml` 已在 .gitignore 中）。
- 免费模型 Key 由部署者统一配置；付费模型 Key 由用户在「API 设置」页填写，仅保存在其当前会话内存中。
- 历史工作保存在访问者的浏览器 localStorage 中（仅本浏览器可见，清理浏览器数据会丢失），仅保留最近 30 天。
- 图片支持 JPG / PNG / WebP / GIF，超大图片会自动压缩后发送。
- 豆包模型 ID 以火山方舟控制台实际为准，如需更换请修改 `app.py` 中 `MODEL_OPTIONS` / `CHAT_MODEL_OPTIONS` 的对应 `model` 字段。

## 项目结构

```
ai图片分析师/
├── app.py                  # Streamlit 主程序（图片分析 / API 设置 / 历史工作）
├── test_api.py             # 多平台 API 连通性测试脚本
├── requirements.txt        # 依赖
├── .gitignore              # 忽略 secrets 等敏感文件
├── .streamlit/secrets.toml # 本地密钥配置（不入库）
└── README.md
```
