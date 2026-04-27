"""
AES加密模块
基于 AES加密 实现说话人声纹信息的加密解密
"""

import base64
import logging
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad

from config.voice_config import AES_KEY

# 获取模块级 logger
logger = logging.getLogger(__name__)


class AESCipher:
    """AES加密类"""

    def __init__(self, key: bytes = AES_KEY):
        """
        key长度必须是16/24/32字节
        """
        self.key = key
        self.block_size = AES.block_size

    def encrypt(self, data: bytes) -> str:
        cipher = AES.new(self.key, AES.MODE_CBC)
        ct_bytes = cipher.encrypt(pad(data, self.block_size))
        iv = cipher.iv
        encrypted = base64.b64encode(iv + ct_bytes).decode('utf-8')
        return encrypted

    def decrypt(self, encrypted_data: str) -> bytes:
        try:
            raw = base64.b64decode(encrypted_data)
            iv = raw[:self.block_size]
            ct = raw[self.block_size:]
            cipher = AES.new(self.key, AES.MODE_CBC, iv)
            return unpad(cipher.decrypt(ct), self.block_size)
        except Exception as e:
            logger.exception(f"解密失败: {e}")
            raise

