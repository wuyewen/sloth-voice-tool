"""
智能语音识别与说话人识别系统 - 核心逻辑
"""
import logging
import os
import json
import threading
import uuid

from config.voice_config import SPEAKER_THRESHOLD, TEMPORARY_DIR
# 导入自定义模块
from modules.speaker_manager import get_speaker_manager
from modules.speech_pipeline import get_speech_pipeline
from modules.voice_db import VoiceDB

# 全局变量
pipeline = None
speaker_manager = None

# 获取模块级 logger
logger = logging.getLogger(__name__)

def initialize_models():
    """初始化模型"""
    global pipeline, speaker_manager
    try:
        print("🔄 开始初始化模型...")

        # 先尝试初始化说话人管理器
        print("📝 初始化说话人管理器...")
        speaker_manager = get_speaker_manager()
        print("✅ 说话人管理器初始化成功")

        # 再初始化完整流水线
        print("🔧 初始化语音处理流水线...")
        pipeline = get_speech_pipeline()
        print("✅ 语音处理流水线初始化成功")

        return "✅ 模型加载成功"
    except Exception as e:
        error_msg = f"❌ 模型加载失败: {str(e)}"
        print(error_msg)
        logger.exception("❌ 模型加载失败")

def format_timestamp(timestamp):
    """格式化时间戳为可读格式"""
    if timestamp is None:
        return "00:00"

    # 检测时间戳单位：如果数值很大（>3600），可能是毫秒；否则是秒
    seconds = timestamp / 1000  # 毫秒转秒
    minutes = int(seconds // 60)
    seconds = int(seconds % 60)
    return f"{minutes:02d}:{seconds:02d}"

def process_audio_file(audio_file, language, speaker_ids):
    """处理音频文件，异步执行"""
    if audio_file is None:
        logger.error("转录音频-音频文件必传")
        raise ValueError("请上传音频文件")

    task_id = f"{uuid.uuid4()}"
    db = VoiceDB()
    db.insert_task(task_id)
    temp_path = None

    def _run():
        try:
            temp_path = audio_file
            # 先对文件进行转存
            result = pipeline.process_audio(
                audio_input=audio_file,
                language=language,
                speaker_ids=speaker_ids
            )
            logger.info(f"转录结束, 任务ID：{task_id}, 结果: {result}")
            if result["success"]:
                db.update_tasks(task_id, 2, json.dumps(result))
            else:
                db.update_tasks(task_id, -1, json.dumps(result))

        except Exception as e:
            logger.exception(f"任务{task_id}处理异常")
            db.update_tasks(task_id, -1, json.dumps({"error": str(e)}, ensure_ascii=False))

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    threading.Thread(target=_run, daemon=True).start()
    return task_id

def register_speaker(audio_file, verify_speech):
    """注册说话人"""
    if audio_file is None:
        logger.error("注册说话人-音频文件必传")
        raise ValueError("请上传音频文件")

    logger.info(f"注册说话人-音频文件路径: {audio_file}")

    # 检查音频文件
    if isinstance(audio_file, str) and not os.path.exists(audio_file):
        logger.error(f"注册说话人-音频文件不存在{audio_file}")
        raise ValueError("请上传音频文件")

    result = pipeline.register_speaker(
        audio_input=audio_file,
        verify_speech=verify_speech
    )

    logger.info(f"注册说话人-注册结果: {result}")
    return result



def delete_speaker(speaker_id):
    """删除说话人"""
    pipeline.delete_speaker(speaker_id)

def get_task(task_id):
    return pipeline.get_task(task_id)

def get_system_status():
    """获取系统状态"""
    status = pipeline.get_pipeline_status()

    return {
        "recognizer_model": status['speech_recognizer']['model_name'],
        "verifier_model": status['speaker_verifier']['model_name'],
        "similarity_threshold": SPEAKER_THRESHOLD
    }
