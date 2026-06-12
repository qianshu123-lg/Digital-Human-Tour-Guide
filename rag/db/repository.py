# rag/db/repository.py

import pymysql
from rag.db.connection import get_connection


class ScenicRepository:

    @staticmethod
    def get_spot_by_name(name):

        conn = get_connection()

        cursor = conn.cursor(
            pymysql.cursors.DictCursor
        )

        sql = """
        SELECT
            spot_name,
            location_desc,
            culture_meaning,
            detail_intro,
            opening_hours
        FROM attraction_spot s
        LEFT JOIN attraction_area a
        ON s.area_id = a.area_id
        WHERE spot_name LIKE %s
        """

        cursor.execute(
            sql,
            (f"%{name}%",)
        )

        result = cursor.fetchall()

        cursor.close()
        conn.close()

        return result

    @staticmethod
    def get_ticket_info(area_id):

        conn = get_connection()

        cursor = conn.cursor(
            pymysql.cursors.DictCursor
        )

        cursor.execute(
            """
            SELECT
                ticket_name,
                price,
                description
            FROM ticket_type
            WHERE area_id=%s
            """,
            (area_id,)
        )

        result = cursor.fetchall()

        cursor.close()
        conn.close()

        return result

    @staticmethod
    def get_route_info(area_id):

        conn = get_connection()

        cursor = conn.cursor(
            pymysql.cursors.DictCursor
        )

        cursor.execute(
            """
            SELECT
                route_name,
                duration,
                description
            FROM route
            WHERE area_id=%s
            """,
            (area_id,)
        )

        result = cursor.fetchall()

        cursor.close()
        conn.close()

        return result