# rag/db/repository.py
import pymysql
from rag.db.connection import get_connection


class ScenicRepository:
    """景区数据仓库"""

    @staticmethod
    def get_open_time():
        """获取开放时间"""
        conn = get_connection()
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute("SELECT open_time, ticket_price FROM scenic_info LIMIT 1")
        result = cursor.fetchone()
        cursor.close()
        conn.close()
        return result

    @staticmethod
    def get_performance_times():
        """获取表演时间"""
        conn = get_connection()
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute("SELECT name, time_schedule, duration FROM performances")
        results = cursor.fetchall()
        cursor.close()
        conn.close()
        return results

    @staticmethod
    def get_attraction_info(name=None):
        """获取景点信息"""
        conn = get_connection()
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        if name:
            cursor.execute("SELECT * FROM attractions WHERE name LIKE %s", (f'%{name}%',))
        else:
            cursor.execute("SELECT * FROM attractions")
        results = cursor.fetchall()
        cursor.close()
        conn.close()
        return results