"""
说话人标记与管理模块
基于 3D-Speaker 实现说话人注册、识别和管理
"""

import logging
from datetime import datetime
from typing import Dict, List, Union
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config.voice_config import SPEAKER_THRESHOLD
from modules.aes_cipher import AESCipher
from modules.voice_db import VoiceDB
from modules.speaker_verification import SpeakerVerifier, get_speaker_verifier

# 配置日志
# 获取模块级 logger
logger = logging.getLogger(__name__)


class SpeakerManager:
    """说话人管理类"""

    def __init__(self):
        """
            说话人管理器
        """
        self.similarity_threshold = SPEAKER_THRESHOLD
        self.verifier = get_speaker_verifier()
        self.aes_cipher = AESCipher()
        self.db = VoiceDB()

    def _serialize_embedding(self, embedding: np.ndarray) -> bytes:
        # 转成bytes，使用np.save到内存
        from io import BytesIO
        buffer = BytesIO()
        np.save(buffer, embedding)
        return buffer.getvalue()

    def _deserialize_embedding(self, data: bytes) -> np.ndarray:
        from io import BytesIO
        buffer = BytesIO(data)
        buffer.seek(0)
        embedding = np.load(buffer)
        return embedding

    def _encrypt_embedding(self, embedding: np.ndarray) -> str:
        raw = self._serialize_embedding(embedding)
        encrypted = self.aes_cipher.encrypt(raw)
        return encrypted

    def _decrypt_embedding(self, encrypted_str: str) -> np.ndarray:
        raw = self.aes_cipher.decrypt(encrypted_str)
        embedding = self._deserialize_embedding(raw)
        return embedding

    def register_speaker(self, audio_input: Union[str, bytes]):
        """
            注册说话人信息

            Args:
                audio_input: 说话人音频
        """
        # 生成唯一ID
        speaker_id = f"speaker_{int(datetime.utcnow().timestamp() * 1000)}"  # 毫秒时间戳避免冲突
        try:
            logger.info(f"注册说话人: {speaker_id}")

            # 提取声纹向量
            embedding = self.verifier.extract_embedding(audio_input)
            encrypted_embedding = self._encrypt_embedding(embedding)

            # 插入新记录
            self.db.insert_speaker(speaker_id, encrypted_embedding)

            logger.info(f"说话人ID={speaker_id} 注册成功")
            return speaker_id
        except Exception as e:
            logger.exception(f"注册说话人: {speaker_id}，失败")
            raise

    def get_embeddings_by_ids(self, speaker_ids: List[str]) -> Dict[str, np.ndarray]:
        """
            查询说话人信息

            Args:
                speaker_ids: 说话人ID集合
        """
        # 返回字典 {speaker_id: embedding}
        records = self.db.get_speakers_by_ids(speaker_ids)
        result = {}
        for rec in records:
            try:
                embedding = self._decrypt_embedding(rec["embedding"])
                result[rec["speaker_id"]] = embedding
            except Exception as e:
                logger.exception(f"解密说话人 {rec['speaker_id']} 的声纹失败")
        return result

    def delete_speaker(self, speaker_id: str):
        self.db.delete_speaker(speaker_id)
        logger.info(f"说话人 {speaker_id} 已删除")

    def identify_speaker(self,
                         audio_input: Union[str, bytes],
                         top_k: int = 3,
                         speaker_ids: List[str] = None) -> Dict:
        try:
            logger.info("开始说话人识别...")

            # 如果speaker_ids为空，直接返回
            if speaker_ids is None or len(speaker_ids) == 0:
                return {"success": True, "message": "speaker_ids为空，不需要识别", "candidates": []}

            query_embedding = self.verifier.extract_embedding(audio_input)
            full_speakers = self.get_embeddings_by_ids(speaker_ids)

            # 计算相似度
            sims = []
            for speaker_id, emb in full_speakers.items():
                if emb is None:
                    continue
                sim = cosine_similarity(query_embedding.reshape(1, -1), emb.reshape(1, -1))[0][0]
                sims.append({
                    "speaker_id": speaker_id,
                    "similarity": float(sim)
                })

            # 按相似度排序
            sims.sort(key=lambda x: x["similarity"], reverse=True)

            # 获取最佳匹配
            if sims and sims[0]["similarity"] >= self.similarity_threshold:
                best_match = sims[0]
                logger.info(f"识别成功: {best_match['speaker_id']} (相似度: {best_match['similarity']:.4f})")
            else:
                # 相似度过低，标记为未知说话人
                best_match = {
                    "speaker_id": "unknown",
                    "similarity": sims[0]["similarity"] if sims else 0.0
                }
                logger.info("未找到匹配的说话人，标记为未知")

            # 返回top_k个候选
            top_candidates = sims[:top_k]

            return {
                "success": True,
                "best_match": best_match,
                "candidates": top_candidates,
                "threshold": self.similarity_threshold,
                "query_embedding_shape": query_embedding.shape
            }
        except Exception as e:
            logger.exception(f"说话人识别失败，speaker_ids={speaker_ids}")
            return {"success": False, "message": f"识别失败: {str(e)}", "candidates": []}

# 全局说话人管理器实例
_global_manager = None

def get_speaker_manager(**kwargs) -> SpeakerManager:
    """获取全局说话人验证器实例"""
    global _global_manager

    if _global_manager is None:
        _global_manager = SpeakerManager(**kwargs)

    return _global_manager





