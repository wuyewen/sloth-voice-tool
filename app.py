"""
智能语音识别与说话人识别系统
"""
import logging
import shutil
from pathlib import Path
from typing import List

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form

# 假设配置模块中有这些变量定义
from config.voice_config import TEMPORARY_DIR, RUN_PORT
from config.logging_config import init_logging_and_scheduler
from core import (
    initialize_models,
    register_speaker,
    delete_speaker,
    get_task,
    get_system_status,
    process_audio_file
)

app = FastAPI(title="智能语音识别与说话人识别系统")

# 初始化日志和定时任务
scheduler = init_logging_and_scheduler()

# 获取模块级 logger
logger = logging.getLogger(__name__)


@app.on_event("shutdown")
def shutdown_scheduler():
    scheduler.shutdown()


# 初始化模型
initialize_models()


# ========== 通用错误响应辅助函数 ==========
def error_response(message: str, detail: str = "", code: int = 400) -> dict:
    """统一错误响应格式"""
    return {
        "code": code,
        "success": False,
        "message": message,
        "data": detail
    }


# ========== 接口实现 ==========

@app.get('/api/status')
def api_get_status():
    """获取系统状态"""
    try:
        status = get_system_status()
        return {
            "code": 200,
            "success": True,
            "message": "查询成功",
            "data": status
        }
    except Exception as e:
        logger.exception("获取系统状态失败")  # 自动记录堆栈
        return error_response("查询异常", str(e))


@app.post('/api/speaker/register')
def api_register_speaker(
    audio: UploadFile = File(...),
    verify_speech: bool = Form(True)
):
    """
    注册说话人接口

    Args:
        audio: 说话人音频
        verify_speech: 是否验证音频质量
    """
    temp_path = None
    try:
        # 确保临时目录存在
        temp_dir = Path(TEMPORARY_DIR)
        temp_dir.mkdir(parents=True, exist_ok=True)

        # 使用 Path 处理路径
        temp_path = temp_dir / audio.filename
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)

        result = register_speaker(str(temp_path), verify_speech)

        return {
            "code": 200,
            "success": True,
            "message": "注册成功",
            "data": result
        }
    except Exception as e:
        logger.exception("注册说话人失败")  # 自动记录异常和堆栈
        return error_response("注册异常", str(e))
    finally:
        # 清理临时文件
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception as cleanup_error:
                logger.warning(f"删除临时文件失败: {temp_path}, 错误: {cleanup_error}")


@app.delete('/api/speaker/delete')
def api_delete_speaker(speaker_id: str):
    """删除说话人接口"""
    try:
        delete_speaker(speaker_id)
        return {
            "code": 200,
            "success": True,
            "message": "删除成功",
            "data": ""
        }
    except Exception as e:
        logger.exception("删除说话人失败")
        return error_response("删除异常", str(e))


@app.get('/api/task')
def api_get_task(task_id: str):
    """查询转录任务进度"""
    try:
        result = get_task(task_id)
        return {
            "code": 200,
            "success": True,
            "message": "查询成功",
            "data": result
        }
    except Exception as e:
        logger.exception("查询任务失败")
        return error_response("查询异常", str(e))


@app.post('/api/process/audio')
def api_process_audio(
    audio: UploadFile = File(...),
    language: str = Form("auto"),
    speaker_ids: List[str] = Form(None)
):
    """
    转录音频接口

    Args:
        audio: 说话人音频
        language: 语言，默认 auto
        speaker_ids: 说话人ID集合，有数据则需要区分说话人
    """
    temp_path = None
    try:
        temp_dir = Path(TEMPORARY_DIR)
        temp_dir.mkdir(parents=True, exist_ok=True)

        temp_path = temp_dir / audio.filename
        # 流式写入，避免大文件占用内存
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(audio.file, f, length=1024 * 1024)  # 1MB chunks

        result = process_audio_file(str(temp_path), language, speaker_ids)

        return {
            "code": 200,
            "success": True,
            "message": "转录成功",
            "data": result
        }
    except Exception as e:
        logger.exception("转录音频失败")
        return error_response("转录异常", str(e))



if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=RUN_PORT, reload=False)