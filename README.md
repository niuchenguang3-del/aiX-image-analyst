# AI 图片数据分析师

一个基于 Streamlit + DeepSeek 视觉模型的多模态图片分析工具。上传图片，AI 自动判断类型并生成分析报告。

## 功能

| 图片类型 | 输出内容 |
| --- | --- |
| 数据图表 | 提取数据（Markdown 表格）+ 数据洞察与结论 |
| 海报 / 宣传图 | 标题、关键信息、宣传亮点结构化整理 + 设计点评 |
| 手绘草图 | 理解草图内容 + 生成可运行的 matplotlib 可视化代码 |
| 其他图片 | 通用画面描述与文字提取 |

## 技术栈

- 后端调用：DeepSeek API（模型 `deepseek-v4-flash-vision-exp`，OpenAI 兼容格式）
- 前端：Streamlit（部署于 Streamlit Cloud）

## 本地运行

1. 安装依赖：

   ```
   pip install -r requirements.txt
   ```

2. 配置 API Key（二选一）：
   - 编辑 `.streamlit/secrets.toml`，填入 `DEEPSEEK_API_KEY`（在 https://platform.deepseek.com/api_keys 创建）
   - 或启动后在页面左侧边栏直接粘贴 Key

3. 启动应用：

   ```
   streamlit run app.py
   ```

## 先测试 API 连通性（推荐）

```
python test_api.py 你的图片路径.jpg
```

调用成功会打印图片描述和 token 用量。

## 部署到 Streamlit Cloud

1. 把本文件夹初始化为 Git 仓库并推送到 GitHub 公开仓库：

   ```
   git init
   git add .
   git commit -m "init"
   git branch -M main
   git remote add origin https://github.com/你的用户名/仓库名.git
   git push -u origin main
   ```

2. 打开 https://share.streamlit.io ，用 GitHub 账号登录。
3. 点击 New app，选择仓库、分支 `main`、主文件 `app.py`。
4. 在应用设置页的 Secrets 面板填入（TOML 格式）：

   ```
   DEEPSEEK_API_KEY = "sk-你的key"
   ```

5. 点击 Deploy，等待部署完成即可获得公开链接。

## 注意事项

- API Key 不要提交到 GitHub（`.streamlit/secrets.toml` 已在 .gitignore 中）。
- 图片支持 JPG / PNG / WebP / GIF；超大图片会自动压缩后发送。
- 模型调用为 OpenAI 兼容格式，切换其他视觉模型只需修改 Secrets 中的 `BASE_URL` 和 `MODEL`（可选）。
- 图片按尺寸折算 token 计费（每张图上限约 384 token），价格与 deepseek-v4-flash 一致。

## 项目结构

```
ai图片分析师/
├── app.py                  # Streamlit 主程序
├── test_api.py             # API 连通性测试脚本
├── requirements.txt        # 依赖
├── .gitignore              # 忽略 secrets 等敏感文件
├── .streamlit/secrets.toml # 本地密钥配置（不入库）
└── README.md
```
