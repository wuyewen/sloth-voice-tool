"""
说话人数据库模块
基于 Mysql 实现说话人信息的crud
"""
import logging
from typing import Dict, List, Optional
import mysql.connector

from modules.aes_cipher import AESCipher
from config.voice_config import DATABASE_DB, DATABASE_HOST, DATABASE_USER, DATABASE_PASSWORD, DATABASE_POOL_NAME, DATABASE_POOL_SIZE, DATABASE_CONNECT_TIMEOUT, DATABASE_AUTH_PLUGIN

# 获取模块级 logger
logger = logging.getLogger(__name__)

class VoiceDB:
    """语言工具crud类"""

    def __init__(self):
        """
            说话人数据库模
       """
        self.config = {
            "host": DATABASE_HOST,
            "user": DATABASE_USER,
            "password": DATABASE_PASSWORD,
            "database": DATABASE_DB,
            "connection_timeout": DATABASE_CONNECT_TIMEOUT,
            "auth_plugin": DATABASE_AUTH_PLUGIN
        }
        self.pool = mysql.connector.pooling.MySQLConnectionPool(
            pool_name=DATABASE_POOL_NAME,
            pool_size=DATABASE_POOL_SIZE,
            **self.config
        )
        self._init_table()

    def _get_conn(self):
        return self.pool.get_connection()

    def _init_table(self):
        """
            初始化数据表
                speakers（说话人表）
                tasks（语言识别任务表）

        :return:
        """
        speaker_sql = """
        CREATE TABLE IF NOT EXISTS speakers (
            speaker_id VARCHAR(32) PRIMARY KEY COMMENT '说话人唯一ID',
            embedding BLOB NOT NULL COMMENT '声纹向量'
        ) CHARACTER SET utf8mb4;
        """
        task_sql = """
        CREATE TABLE IF NOT EXISTS `tasks`  (
            task_id VARCHAR(255) PRIMARY KEY COMMENT '任务ID',
            status TINYINT NOT NULL DEFAULT 0 COMMENT '状态: 1=语音识别中， 2=识别完成',
            result LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NOT NULL COMMENT '识别结果字符串'
        );
        """
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute(speaker_sql)
            cursor.execute(task_sql)
            conn.commit()
        finally:
            cursor.close()
            conn.close()

    def insert_speaker(self, speaker_id: str, encrypted_embedding: str):
        """
            插入说话人信息

            Args:
                speaker_id: 说话人ID
                encrypted_embedding: 加密后的声纹向量
        """
        sql = """
        INSERT INTO speakers 
        (speaker_id, embedding)
        VALUES (%s, %s)
        """
        params = (
            speaker_id,
            encrypted_embedding
        )
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            conn.commit()
        finally:
            cursor.close()
            conn.close()

    def insert_task(self, task_id: str):
        """
            插入识别任务信息

            Args:
                task_id: 任务ID
        """
        sql = """
        INSERT INTO tasks 
        (task_id, status, result)
        VALUES (%s, %s, %s)
        """
        params = (
            task_id,
            1,
            ""
        )
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            conn.commit()
        finally:
            cursor.close()
            conn.close()

    def delete_speaker(self, speaker_id: str):
        """
            删除说话人信息

            Args:
                speaker_id: 说话人ID
        """
        sql = "DELETE FROM speakers WHERE speaker_id=%s"
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute(sql, (speaker_id,))
            conn.commit()
        finally:
            cursor.close()
            conn.close()

    def get_speakers_by_ids(self, speaker_ids: List[str]) -> List[Dict]:
        """
            查询说话人信息

            Args:
                speaker_ids: 说话人ID集合
        """
        if not speaker_ids:
            return []
        format_strings = ",".join(["%s"] * len(speaker_ids))
        sql = f"SELECT speaker_id, embedding FROM speakers WHERE speaker_id IN ({format_strings})"
        conn = self._get_conn()
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(sql, tuple(speaker_ids))
            results = cursor.fetchall()
            return results
        finally:
            cursor.close()
            conn.close()

    def get_tasks_by_id(self, task_id: str) -> Optional[Dict]:
        """
            查询识别任务信息

            Args:
                task_id: 任务ID
        """
        sql = f"SELECT task_id, status, result FROM tasks WHERE task_id = %s"
        conn = self._get_conn()
        try:
            cursor = conn.cursor(dictionary=True)
            cursor.execute(sql, (task_id,))
            result = cursor.fetchone()
            return result
        finally:
            cursor.close()
            conn.close()

    def update_tasks(self, task_id: str, status: int, result: str):
        """
            更新识别任务信息

            Args:
                task_id: 任务ID
                status:  任务状态: 1=语音识别中， 2=识别完成， 3=说话人识别中
                result:  识别结果
        """
        sql = """
        UPDATE tasks SET status=%s, result=%s WHERE task_id=%s
        """
        params = (status, result, task_id)
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            conn.commit()
        finally:
            cursor.close()
            conn.close()

_global_voice_db = None

def get_voice_db_manager(**kwargs) -> VoiceDB:
    """获取全局说话人验证器实例"""
    global _global_voice_db

    if _global_voice_db is None:
        _global_voice_db = VoiceDB(**kwargs)

    return _global_voice_db






