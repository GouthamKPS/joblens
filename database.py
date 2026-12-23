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

UPSERT_JOB_SQL = """
insert into jobs (
  source, external_id, title, company_name, location, remote_allowed,
  experience_level, work_type, salary_min, salary_max, pay_period, url,
  description, listed_at, expires_at,content_hash
) values (
  %(source)s, %(external_id)s, %(title)s, %(company_name)s, %(location)s, %(remote_allowed)s,
  %(experience_level)s, %(work_type)s, %(salary_min)s, %(salary_max)s, %(pay_period)s, %(url)s,
  %(description)s, %(listed_at)s, %(expires_at)s, 
  %(content_hash)s
)
on conflict (source, external_id) do update set
  title = excluded.title,
  company_name = excluded.company_name,
  location = excluded.location,
  remote_allowed = excluded.remote_allowed,
  experience_level = excluded.experience_level,
  work_type = excluded.work_type,
  salary_min = excluded.salary_min,
  salary_max = excluded.salary_max,
  pay_period = excluded.pay_period,
  url = excluded.url,
  description = excluded.description,
  listed_at = excluded.listed_at,
  expires_at = excluded.expires_at,
  content_hash = excluded.content_hash,
  updated_at = now()
where jobs.content_hash is distinct from excluded.content_hash
returning id
"""

def upsert_job(cur,job):
    cur.execute(UPSERT_JOB_SQL,job)
    row = cur.fetchone()
    return row[0] if row else None

def replace_chunks(cur,job_id,texts,vectors):
    cur.execute("delete from job_chunks where job_id = %s", (job_id,))
    cur.executemany(
        """insert into job_chunks(job_id,chunk_index,content,embedding)
        values(%s,%s,%s,%s)""",
        [
            (job_id,i,text,vec) for i,(text,vec) in enumerate(zip(texts,vectors))
        ]
    )