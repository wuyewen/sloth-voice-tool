# 🎤 智能语音识别与说话人识别系统
[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Supported-blue.svg)](https://www.docker.com/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-teal.svg)](https://fastapi.tiangolo.com/)

基于 FunASR + SenseVoice + CAM++ 构建的完整语音处理系统，提供高性能的语音识别、说话人注册与识别功能。

## ✨ 功能特性

- 🎯 **多语言语音识别**：支持中文、英文、日文、韩文等多种语言的自动识别
- 👤 **说话人识别**：基于声纹特征的高精度说话人验证和识别（CAM++ 模型）
- 🏷️ **说话人管理**：支持说话人注册、删除和查询管理
- ⏱️ **时间戳支持**：精确到毫秒级的语音分段和时间戳标注
- 🔄 **异步处理**：音频转录采用异步任务机制，支持大文件处理
- 💾 **任务持久化**：基于 MySQL 的任务状态管理和结果存储
- 🔐 **数据安全**：支持 AES 加密保护敏感数据

## 🏗️ 技术架构

### 处理流程

```
音频输入 → VAD检测 → 语音识别 → 说话人识别 → 结果输出
    ↓         ↓         ↓          ↓         ↓
  FSMN-VAD  SenseVoice   CAM++   向量检索匹配  标记管理
```

### 系统架构

```
┌─────────────────────────────────────────────┐
│              FastAPI Web Service             │
├─────────────────────────────────────────────┤
│         Speech Processing Pipeline          │
│  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
│  │ 语音识别  │  │说话人验证  │  │说话人管理   │  │
│  │(SenseVoice)│ │(CAM++)  │  │           │ │
│  └──────────┘  └──────────┘  └───────────┘ │
└─────────────────────────────────────────────┘
```

## 🧠 核心模型

| 模型 | 用途 | 参数量 | 说明 |
|------|------|--------|------|
| **SenseVoice** | 多语言语音识别 | 234M | 支持中、英、日、韩等多语言，带标点恢复 |
| **CAM++** | 说话人验证 | 7.2M | 高性能声纹提取模型，支持16k采样率 |
| **FSMN-VAD** | 语音活动检测 | 0.4M | 精准检测语音起止点，提升识别效率 |
| **CT-PUNC** | 标点恢复 | - | 自动添加标点符号，提升文本可读性 |

### 模型配置

- **识别模型**: `paraformer-zh`（默认）
- **VAD 模型**: `fsmn-vad`
- **标点模型**: `ct-punc`
- **说话人模型**: `iic/speech_campplus_sv_zh-cn_16k-common`
- **运行设备**: CPU（可配置为 GPU）
- **相似度阈值**: 0.75（可配置）

## 🚀 快速开始

### 1. 环境要求

- **Python**: == 3.10（推荐）或 >= 3.8
- **PyTorch**: >= 1.13.0
- **FunASR**: == 1.3.1（开发测试版本）
- **操作系统**: Linux / macOS / Windows
- **内存**: 建议 8GB+（模型加载需要）
- **存储**: 建议 10GB+（模型文件约 3-5GB）

### 2. 安装依赖

```bash
# 使用清华镜像源加速安装
pip3 install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或者使用默认源
pip3 install -r requirements.txt
```

> **注意**: 首次运行时，模型会自动从 ModelScope 下载，请确保网络连接正常。

### 3. 修改配置文件
将voice_config.py.example 改名为 voice_config.py，并修改配置项。  

### 4. 数据库配置

系统使用 MySQL 存储任务信息，需要配置数据库连接：

编辑 `config/voice_config.py`:

```python
DATABASE_HOST = "localhost"
DATABASE_USER = "your_user"
DATABASE_PASSWORD = "your_password"
DATABASE_DB = "your_database"
```

创建数据库：
```sql
CREATE DATABASE your_database CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

### 5. 运行应用

```bash
# 直接运行
python app.py
```

服务启动后，访问 `http://localhost:7831/docs` 查看 API 文档。

### 6. Docker 部署（可选）

```bash
# 构建镜像
docker build -t sloth-voice-tool .

# 运行容器
docker run -d \
  -p 7831:7831 \
  -v ./data:/app/data \
  -v ./logs:/app/logs \
  -v ./config/voice_config.py:/app/config/voice_config.py \
  --name sloth-voice-tool-server \
  sloth-voice-tool
```


## 📁 项目结构

```
sloth-voice-tool/
├── app.py                      # FastAPI 应用入口
├── core.py                     # 核心业务逻辑
├── config/
│   ├── __init__.py
│   ├── voice_config.py        # 系统配置文件
│   └── logging_config.py      # 日志配置
├── modules/
│   ├── __init__.py
│   ├── speech_pipeline.py     # 语音处理流水线（核心）
│   ├── speech_recognition.py  # 语音识别模块
│   ├── speaker_verification.py # 说话人验证模块
│   ├── speaker_manager.py     # 说话人管理模块
│   ├── voice_db.py            # 数据库操作模块
│   └── aes_cipher.py          # AES 加密模块
├── data/
│   └── tmp/                   # 临时文件目录（自动创建）
├── logs/                      # 日志目录（自动创建）
├── requirements.txt           # Python 依赖
├── dockerfile                 # Docker 配置文件
└── README.md                  # 项目文档
```

## ⚙️ 配置说明

主要配置文件：`config/voice_config.py`

## 🔧 优化建议
### 性能优化

1. **GPU 加速**
   - 修改 `RUN_DEVICE = "cuda"` 启用 GPU
   - 安装 CUDA 版本的 PyTorch：`pip install torch --index-url https://download.pytorch.org/whl/cu118`
   - 可提升 3-5 倍处理速度

2. **模型本地化**（内网环境适用）
   ```python
   # 将模型下载到本地后，修改配置为本地路径
   RECOGNITION_MODEL_NAME = "/path/to/local/paraformer-zh"
   VERIFY_CAMP_MODEL = "/path/to/local/campplus"
   ```

3. **批量处理优化**
   - 调整 `batch_size_s` 参数（默认 60秒）
   - 根据内存大小调整并发任务数
   - 使用消息队列（如 Redis/RabbitMQ）管理任务

4. **音频预处理**
   - 统一音频采样率为 16kHz
   - 转换为单声道处理
   - 降噪处理提升识别准确率

5. **缓存机制**
   - 对常用说话人声纹向量进行缓存
   - 使用 Redis 缓存热点任务结果
   - FAISS 索引定期重建优化检索速度

### 功能增强

6. **热词支持**
   - FunASR 支持自定义热词提升特定词汇识别率
   - 可通过 API 参数传入热词列表
   - 适用于专业领域术语识别

7. **音频格式限制**
   - 在 API 层增加文件格式白名单校验
   - 支持格式：wav, mp3, flac, m4a, ogg
   - 最大文件大小限制（建议 < 100MB）

8. **说话人管理界面**
   - 集成 Gradio/Web UI 进行管理
   - 声纹库可视化展示
   - 支持批量导入/导出说话人

9. **响应优化**
   - 精简返回字段，移除调试信息
   - 增加分页支持（长文本场景）
   - 支持多种输出格式（JSON/TXT/SRT）

10. **监控与告警**
    - 集成 Prometheus + Grafana 监控
    - 任务失败告警通知
    - 性能指标收集（QPS、延迟、成功率）

## ⚠️ 注意事项
### 依赖安装问题

**FFmpeg 警告**:
```
Notice: ffmpeg is not installed. torchaudio is used to load audio
```

**解决方案**:
```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# CentOS/RHEL
sudo yum install ffmpeg

# macOS
brew install ffmpeg

# Windows
# 从 https://ffmpeg.org/download.html 下载并添加到 PATH
```

### 常见问题

1. **模型下载失败**
   - 检查网络连接，确保能访问 ModelScope
   - 使用代理或离线下载模型到本地
   - 查看 `~/.cache/modelscope/hub/` 目录权限

2. **内存不足**
   - 降低 `batch_size_s` 参数
   - 使用 CPU 模式而非 GPU（GPU 显存要求更高）
   - 关闭不必要的后台进程

3. **数据库连接失败**
   - 确认 MySQL 服务已启动
   - 检查 `voice_config.py` 中的数据库配置
   - 确保数据库 已创建

4. **说话人识别准确率低**
   - 提高注册音频质量（清晰、无噪音、3-5秒以上）
   - 调整 `SPEAKER_THRESHOLD` 阈值（降低可提高召回率）
   - 使用更多样化的注册音频（不同语速、语调）

5. **音频处理速度慢**
   - 启用 GPU 加速
   - 优化音频文件大小（压缩、降采样）
   - 使用 VAD 跳过静音片段（已默认启用）


## 🛡️ 安全建议

1. **访问控制**
   - 生产环境建议添加 API 认证（JWT/OAuth2）
   - 使用 HTTPS 加密传输
   - 限制 API 调用频率（Rate Limiting）

2. **数据安全**
   - 敏感音频文件及时清理（已实现自动清理）
   - 声纹数据加密存储（已支持 AES）
   - 定期备份数据库和声纹库

3. **隐私保护**
   - 遵守当地法律法规关于语音数据的规定
   - 获取用户明确授权后再采集声纹
   - 提供数据删除机制（已实现）

# ⚠️ 免责声明
本项目仅供学习和研究使用：
- 只是提供一种业务思路，请勿用于非法用途
- 作者不对任何直接或间接损失负责
- 使用者应自行评估风险
- 不建议在生产环境直接使用

# 📝 说明
本项目是个人开发的小工具，主要用于学习和实践。  
代码质量和稳定性不保证，欢迎参考使用。  
技术本是服务于人的，不要用其做违法事情。  

## 🙏 致谢

- [FunASR](https://github.com/alibaba-damo-academy/FunASR) - 阿里达摩院开源语音识别工具包
- [ModelScope](https://modelscope.cn/) - 魔搭社区模型平台
- [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) - 多语言语音理解模型
- [CAM++](https://github.com/alibaba-damo-academy/3D-Speaker) - 说话人验证模型


