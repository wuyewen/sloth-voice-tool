"""
说话人验证模块
基于 CAM++ 模型实现说话人验证和特征提取
"""

import os
import logging
import numpy as np
from typing import Dict, Union
import torch
from funasr import AutoModel

from config.voice_config import SPEAKER_THRESHOLD, VERIFY_CAMP_MODEL, VERIFY_CAMP_BACKUP_MODEL


def check_audio_file(audio_path: str) -> Dict:
    """检查音频文件的基本信息"""
    try:
        if not os.path.exists(audio_path):
            return {"valid": False, "error": f"文件不存在: {audio_path}"}

        file_size = os.path.getsize(audio_path)
        if file_size == 0:
            return {"valid": False, "error": "文件大小为0"}

        # 检查文件扩展名
        ext = os.path.splitext(audio_path)[1].lower()
        supported_formats = ['.wav', '.mp3', '.flac', '.m4a', '.aac']
        if ext not in supported_formats:
            return {"valid": False, "error": f"不支持的音频格式: {ext}"}

        return {
            "valid": True,
            "size": file_size,
            "format": ext,
            "path": audio_path
        }
    except Exception as e:
        return {"valid": False, "error": f"检查文件时出错: {str(e)}"}


# 配置日志
# 获取模块级 logger
logger = logging.getLogger(__name__)


class SpeakerVerifier:
    """说话人验证器类"""

    def __init__(self):
        """
        初始化说话人验证器
        """
        self.model_name = VERIFY_CAMP_MODEL
        self.device = "cpu"
        self.threshold = SPEAKER_THRESHOLD
        self.cache_dir = None
        self.model = None
        self.backup_models = VERIFY_CAMP_BACKUP_MODEL

        # 初始化模型
        self._load_model()

    def _load_model(self):
        """加载说话人验证模型"""
        models_to_try = [self.model_name] + [m for m in self.backup_models if m != self.model_name]

        for model_name in models_to_try:
            try:
                logger.info(f"正在尝试加载说话人验证模型: {model_name}")
                logger.info(f"设备: {self.device}")

                # 配置模型参数
                model_kwargs = {
                    "model": model_name,
                    "device": self.device,
                }

                if self.cache_dir:
                    model_kwargs["cache_dir"] = self.cache_dir
                    logger.info(f"使用缓存目录: {self.cache_dir}")

                # 加载模型
                logger.info("开始加载 AutoModel...")
                self.model = AutoModel(**model_kwargs)
                self.model_name = model_name  # 更新实际使用的模型名称
                logger.info(f"说话人验证模型加载成功: {model_name}")

                # 测试模型是否可用
                logger.info("测试模型可用性...")
                model_info = self.get_model_info()
                logger.info(f"模型信息: {model_info}")
                return  # 成功加载，退出循环

            except Exception as e:
                logger.warning(f"模型 {model_name} 加载失败: {str(e)}")
                if model_name == models_to_try[-1]:  # 最后一个模型也失败了
                    logger.exception(f"所有备用模型都加载失败")
                    raise
                else:
                    logger.info(f"尝试下一个备用模型...")

    def extract_embedding(self, audio_input: Union[str, bytes]) -> np.ndarray:
        """
        提取说话人特征向量

        Args:
            audio_input: 音频文件路径或音频数据

        Returns:
            说话人特征向量
        """
        if self.model is None:
            raise RuntimeError("模型未正确加载")

        try:
            logger.info(f"开始提取说话人特征: {audio_input}")

            # 检查音频文件
            if isinstance(audio_input, str):
                audio_check = check_audio_file(audio_input)
                if not audio_check["valid"]:
                    raise ValueError(f"音频文件检查失败: {audio_check['error']}")
                logger.info(f"音频文件检查通过: {audio_check}")

            # 提取特征
            logger.info("调用模型进行特征提取...")
            result = self.model.generate(input=audio_input)

            logger.info(f"模型返回结果类型: {type(result)}")
            logger.info(f"模型返回结果长度: {len(result) if result else 0}")

            if result and len(result) > 0:
                logger.info(f"结果第一项内容: {result[0]}")
                logger.info(f"结果第一项键: {list(result[0].keys()) if isinstance(result[0], dict) else 'Not a dict'}")

                # 尝试多种可能的键名
                embedding = None
                possible_keys = ["embedding", "embeddings", "feature", "features", "vector", "output"]

                for key in possible_keys:
                    if isinstance(result[0], dict) and key in result[0]:
                        embedding = result[0][key]
                        logger.info(f"找到特征向量，键名: {key}")
                        break

                # 如果没找到，尝试直接使用结果
                if embedding is None:
                    if isinstance(result[0], (np.ndarray, torch.Tensor)):
                        embedding = result[0]
                        logger.info("直接使用结果作为特征向量")
                    elif isinstance(result[0], dict):
                        # 尝试获取第一个数组类型的值
                        for key, value in result[0].items():
                            if isinstance(value, (np.ndarray, torch.Tensor)):
                                embedding = value
                                logger.info(f"使用键 {key} 的值作为特征向量")
                                break

                if embedding is not None:
                    logger.info(f"原始特征向量类型: {type(embedding)}")
                    logger.info(f"原始特征向量形状: {embedding.shape if hasattr(embedding, 'shape') else 'No shape'}")

                    # 确保是 numpy 数组
                    if isinstance(embedding, torch.Tensor):
                        embedding = embedding.cpu().numpy()
                        logger.info("转换 Tensor 为 numpy 数组")

                    # 确保是一维数组
                    if len(embedding.shape) > 1:
                        embedding = embedding.flatten()
                        logger.info(f"展平为一维数组，新形状: {embedding.shape}")

                    # 检查向量是否有效
                    if embedding.size == 0:
                        raise ValueError("特征向量为空")

                    # 标准化特征向量
                    norm = np.linalg.norm(embedding)
                    if norm > 0:
                        embedding = embedding / norm
                        logger.info("特征向量标准化完成")
                    else:
                        raise ValueError("特征向量的范数为0，无法标准化")

                    logger.info(f"最终特征向量维度: {embedding.shape}")
                    return embedding
                else:
                    raise ValueError("在模型输出中未找到特征向量")
            else:
                raise ValueError("模型返回结果为空")

        except Exception as e:
            logger.exception("特征提取失败")
            raise


    def set_threshold(self, threshold: float):
        """设置相似度阈值"""
        self.threshold = threshold
        logger.info(f"相似度阈值已设置为: {threshold}")

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "threshold": self.threshold,
            "model_loaded": self.model is not None
        }


# 全局说话人验证器实例
_global_verifier = None


def get_speaker_verifier(**kwargs) -> SpeakerVerifier:
    """获取全局说话人验证器实例"""
    global _global_verifier

    if _global_verifier is None:
        _global_verifier = SpeakerVerifier(**kwargs)

    return _global_verifier


def extract_speaker_embedding(audio_input: Union[str, bytes],
                              **kwargs) -> np.ndarray:
    """便捷的特征提取函数"""
    verifier = get_speaker_verifier()
    return verifier.extract_embedding(audio_input)


