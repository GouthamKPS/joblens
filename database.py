import os
import psycopg

from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

def get_connection():
    conn = psycopg.connect(
        os.environ["DATABASE_URL"],
        connect_timeout=10,
        keepalives=1, keepalives_idle=20, keepalives_interval=5, keepalives_count=3,
        prepare_threshold=None,
    )
    register_vector(conn)
    conn.execute("set statement_timeout = '45s'")   
    conn.commit()
    return conn