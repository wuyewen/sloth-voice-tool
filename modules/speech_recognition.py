"""
语音识别模块
基于 FunASR + SenseVoice 实现多语言语音识别

支持的模型名称：
- 简化名称（推荐）：
  * ASR: "paraformer-zh", "paraformer-en", "SenseVoiceSmall"
  * VAD: "fsmn-vad"
  * PUNC: "ct-punc"

- 完整名称（如果简化名称不工作）：
  * ASR: "damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
  * VAD: "damo/speech_fsmn_vad_zh-cn-16k-common-pytorch"
  * PUNC: "damo/punc_ct-transformer_cn-en-common-vocab471067-large"
"""

import logging
from typing import Dict, Optional, Union
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

from config.voice_config import RECOGNITION_MODEL_NAME, VAD_MODEL, PUNC_MODEL, RUN_DEVICE

# 配置日志
# 获取模块级 logger
logger = logging.getLogger(__name__)


class SpeechRecognizer:
    """语音识别器类"""

    def __init__(self,
                 cache_dir: Optional[str] = None):
        """
        初始化语音识别器

        Args:
            cache_dir: 模型缓存目录
        """
        self.model_name = RECOGNITION_MODEL_NAME
        self.vad_model = VAD_MODEL
        self.punc_model = PUNC_MODEL
        self.device = RUN_DEVICE
        self.cache_dir = cache_dir
        self.model = None

        # 初始化模型
        self._load_model()

    def _load_model(self):
        """加载语音识别模型"""
        try:
            logger.info(f"正在加载语音识别模型: {self.model_name}")

            # 配置模型参数
            model_kwargs = {
                "model": self.model_name,
                "vad_model": self.vad_model,
                "punc_model": self.punc_model,
                "vad_kwargs": {
                    # 1. 延长“必须静音多久才切分”的时间 (最关键)
                    # 单位：毫秒。原默认通常是 800ms。
                    # 改为 1500ms (1.5秒) 意味着：只有说话人停顿超过 1.5秒，才会切断。
                    # 这能把“你好...（停顿1秒）...吃饭了吗”合并成一段，而不是切成两段。
                    "max_end_silence_time": 1500,

                    # 2. 增加最大单段切片时长
                    # 单位：毫秒。建议设大一点，比如 60秒。
                    # 防止一个人连续长篇大论时被强制切断在句子中间。
                    "max_single_segment_time": 60000,

                    # 3. 语音阈值 (0.0 ~ 1.0)
                    # 0.6 是一个比较平衡的值。
                    # 如果太低(如0.2)可能会把呼吸声/噪音切进来；太高可能会漏掉小声说话。
                    "speech_noise_thres": 0.6,
                },
                "device": self.device,
                "batch_size_s": 300,  # 批处理大小
            }

            if self.cache_dir:
                model_kwargs["cache_dir"] = self.cache_dir

            # 加载模型
            self.model = AutoModel(**model_kwargs)
            logger.info("语音识别模型加载成功")

        except Exception as e:
            logger.error(f"模型加载失败: {str(e)}")
            raise

    def recognize(self,
                  audio_input: Union[str, bytes],
                  language: str = "auto",
                  use_itn: bool = True,
                  batch_size_s: int = 60,
                  merge_vad: bool = False,
                  merge_length_s: int = 15) -> Dict:
        """
        语音识别主函数

        Args:
            audio_input: 音频文件路径或音频数据
            language: 语言类型 ("auto", "zh", "en", "yue", "ja", "ko", "nospeech")
            use_itn: 是否使用逆文本标准化
            batch_size_s: 批处理大小（秒）
            merge_vad: 是否合并VAD片段
            merge_length_s: 合并长度（秒）

        Returns:
            识别结果字典
        """
        if self.model is None:
            raise RuntimeError("模型未正确加载")

        try:
            logger.info("开始语音识别...")

            # 执行识别
            result = self.model.generate(
                input=audio_input,
                cache={},
                language=language,
                use_itn=use_itn,
                batch_size_s=batch_size_s,
                merge_vad=merge_vad,
                # 启用句子级别时间戳
                sentence_timestamp=True,
                merge_length_s=merge_length_s,
            )

            # 处理结果
            if result and len(result) > 0:
                text = result[0].get("text", "")

                # 富文本后处理
                if use_itn:
                    text = rich_transcription_postprocess(text)

                # 构建返回结果
                recognition_result = {
                    "text": text,
                    "language": result[0].get("language", language),
                    "timestamp": result[0].get("timestamp", []),
                    "confidence": result[0].get("confidence", 1.0),
                    "raw_result": result[0]
                }

                logger.info(f"识别完成，文本长度: {len(text)}")
                return recognition_result
            else:
                logger.warning("识别结果为空")
                return {
                    "text": "",
                    "language": language,
                    "timestamp": [],
                    "confidence": 0.0,
                    "raw_result": {}
                }

        except Exception as e:
            logger.exception("语音识别失败")
            raise

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            "model_name": self.model_name,
            "vad_model": self.vad_model,
            "device": self.device,
            "model_loaded": self.model is not None
        }


# 全局语音识别器实例
_global_recognizer = None


def get_speech_recognizer(**kwargs) -> SpeechRecognizer:
    """获取全局语音识别器实例"""
    global _global_recognizer

    if _global_recognizer is None:
        _global_recognizer = SpeechRecognizer(**kwargs)

    return _global_recognizer


def recognize_speech(audio_input: Union[str, bytes], **kwargs) -> Dict:
    """便捷的语音识别函数"""
    recognizer = get_speech_recognizer()
    return recognizer.recognize(audio_input, **kwargs)


