"""
语音处理流水线
集成语音识别、说话人验证和管理功能
"""

import logging
from typing import Dict, List, Union
import time
from datetime import datetime
import soundfile as sf
import io

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config.voice_config import SPEAKER_THRESHOLD
from modules.speech_recognition import get_speech_recognizer
from modules.speaker_verification import get_speaker_verifier
from modules.speaker_manager import get_speaker_manager
from modules.voice_db import get_voice_db_manager

# 配置日志
# 获取模块级 logger
logger = logging.getLogger(__name__)


class SpeechProcessingPipeline:
    """语音处理流水线类"""

    def __init__(self,
                 enable_timestamp: bool = True):
        """
        初始化语音处理流水线

        Args:
            speech_recognizer: 语音识别器
            speaker_verifier: 说话人验证器
            speaker_manager: 说话人管理器
            enable_timestamp: 是否启用时间戳
            threshold: 阈值
        """
        self.speech_recognizer = get_speech_recognizer()
        self.speaker_verifier = get_speaker_verifier()
        self.speaker_manager = get_speaker_manager()
        self.voice_db = get_voice_db_manager()
        self.enable_timestamp = enable_timestamp
        self.threshold = SPEAKER_THRESHOLD

        logger.info("语音处理流水线初始化完成")

    def process_audio(self,
                      audio_input: Union[str, bytes],
                      language: str = "auto",
                      speaker_ids: List[str] = None) -> Dict:
        start_time = time.time()

        try:
            logger.info("开始音频处理流水线...")

            # 1. 语音识别
            logger.info("步骤1: 语音识别")
            asr_start = time.time()
            asr_result = self.speech_recognizer.recognize(
                audio_input=audio_input,
                language=language,
                use_itn=True,
                merge_vad=False,
                batch_size_s=60
            )
            asr_time = time.time() - asr_start
            logger.info(f"语音识别完成，耗时: {asr_time:.2f}秒")

            # 2. 说话人识别（speaker_ids不为空时才执行）
            speaker_result = []
            speaker_time = 0

            if speaker_ids:
                logger.info("步骤2: 说话人识别")
                speaker_start = time.time()

                raw_result = asr_result.get("raw_result") or {}
                segments = raw_result.get("sentence_info") or []

                # 确保 audio_input 是 numpy array
                if isinstance(audio_input, str):
                    audio_array, sample_rate = sf.read(audio_input)
                elif isinstance(audio_input, bytes):
                    audio_array, sample_rate = sf.read(io.BytesIO(audio_input))

                audio_array = audio_array.astype(np.float32)
                if audio_array.ndim > 1:
                    audio_array = audio_array[:, 0]

                speaker_results = []
                for segment in segments:
                    start_ms = segment.get("start", 0)
                    end_ms = segment.get("end", 0)

                    # 毫秒转采样点
                    start_sample = int(start_ms * sample_rate / 1000)
                    end_sample = int(end_ms * sample_rate / 1000)
                    seg_audio = audio_array[start_sample:end_sample]

                    if len(seg_audio) == 0:
                        continue

                    verify_result = self.verify_speakers(
                        audio1=seg_audio,
                        speaker_ids=speaker_ids
                    )
                    speaker_results.append({
                        "start": start_ms,
                        "end": end_ms,
                        "text": segment.get("text", ""),
                        "speaker": verify_result.get("best_speaker_id") if verify_result.get(
                            "is_same_speaker") else "unknown",
                        "similarity": verify_result.get("similarity"),
                    })

                speaker_result = speaker_results
                speaker_time = time.time() - speaker_start
                logger.info(f"说话人识别完成，耗时: {speaker_time:.2f}秒")

            # 3. 构建结果
            total_time = time.time() - start_time
            return {
                "success": True,
                "timestamp": datetime.now().isoformat(),
                "processing_time": {
                    "total": total_time,
                    "asr": asr_time,
                    "speaker": speaker_time
                },
                # 完整的转录文本
                "asr_result": asr_result.get("text"),
                # 语言，本身也是funasr的参数
                "language": asr_result.get("language"),
                # 说话人的信息
                "speaker_result": speaker_result
            }

        except Exception as e:
            logger.exception(f"音频处理失败，speaker_ids={speaker_ids}")
            return {
                "success": False,
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
                "processing_time": {
                    "total": time.time() - start_time,
                    "asr": 0,
                    "speaker": 0
                }
            }

    def verify_speakers(self,
                        audio1: Union[str, bytes],
                        speaker_ids: List[str]) -> Dict:
        """
        校验说话人(调用方确认speaker_ids是否为空)

        Args:
            audio1: 待识别音频
            speaker_ids: 待校验说话人ids

        Returns:
            验证结果字典
        """
        try:
            logger.info("开始说话人验证...")

            # 提取待识别音频的特征向量
            embedding1 = self.speaker_verifier.extract_embedding(audio1)

            # 获取所有候选说话人的声纹向量 {speaker_id: embedding}
            speaker_embeddings = self.speaker_manager.get_embeddings_by_ids(speaker_ids)

            best_speaker_id = None
            best_similarity = -1.0

            # 遍历所有候选说话人，找出相似度最高的
            for speaker_id, embedding2 in speaker_embeddings.items():
                similarity = cosine_similarity(
                    embedding1.reshape(1, -1),
                    embedding2.reshape(1, -1)
                )[0][0]

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_speaker_id = speaker_id

            is_same_speaker = best_similarity >= SPEAKER_THRESHOLD

            result = {
                "best_speaker_id": best_speaker_id,
                "similarity": float(best_similarity),
                "threshold": self.threshold,
                "is_same_speaker": is_same_speaker,
            }

            logger.info(
                f"验证完成，最佳匹配: {best_speaker_id}, 相似度: {best_similarity:.4f}, 同一说话人: {is_same_speaker}")
            return result

        except Exception as e:
            logger.exception(f"说话人验证失败，speaker_ids={speaker_ids}")
            raise

    def register_speaker(self,
                         audio_input: Union[str, bytes],
                         verify_speech: bool):
        """
        注册说话人（包含语音验证）

        Args:
            audio_input: 音频文件路径或音频数据
            verify_speech: 是否先验证音频中有语音

        Returns:
            注册结果字典
        """
        logger.info("注册说话人")

        # 可选：先验证音频质量
        if verify_speech:
            asr_result = self.speech_recognizer.recognize(
                audio_input=audio_input,
                language="auto"
            )

            if not asr_result.get("text", "").strip():
                raise ValueError("音频中未检测到有效语音内容")

            logger.info(f"音频验证通过，识别文本: {asr_result['text'][:50]}...")

        # 注册说话人
        register_result = self.speaker_manager.register_speaker(audio_input=audio_input)

        return register_result




    def delete_speaker(self, speaker_id: str) -> Dict:
        """
        删除说话人

        Args:
            speaker_ids: 说话人ID
        """
        logger.info(f"删除说话人 {speaker_id}")

        # 删除说话人
        self.speaker_manager.delete_speaker(speaker_id)
        logger.info(f"删除说话人成功: {speaker_id}")

    def get_task(self, task_id: str) -> Dict:
        """
        查询转录进度

        Args:
            task_id: 任务ID

        Returns:
            查询结果
        """
        logger.info(f"查询任务 {task_id}")

        # 删除说话人
        register_result = self.voice_db.get_tasks_by_id(task_id)
        logger.info(f"查询任务成功: {task_id}")
        return register_result

    def get_pipeline_status(self) -> Dict:
        """获取流水线状态"""
        return {
            "speech_recognizer": self.speech_recognizer.get_model_info(),
            "speaker_verifier": self.speaker_verifier.get_model_info(),
            "pipeline_config": {
                "timestamp_enabled": self.enable_timestamp
            }
        }

# 全局流水线实例
_global_pipeline = None


def get_speech_pipeline(**kwargs) -> SpeechProcessingPipeline:
    """获取全局语音处理流水线实例"""
    global _global_pipeline

    if _global_pipeline is None:
        _global_pipeline = SpeechProcessingPipeline(**kwargs)

    return _global_pipeline


def process_audio(audio_input: Union[str, bytes], **kwargs) -> Dict:
    """便捷的音频处理函数"""
    pipeline = get_speech_pipeline()
    return pipeline.process_audio(audio_input, **kwargs)

