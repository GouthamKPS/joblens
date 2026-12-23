import pandas as pd

JOB_COLUMNS = [
    "source", "external_id", "title", "company_name", "location", "remote_allowed",
    "experience_level", "work_type", "salary_min", "salary_max", "pay_period", "url",
    "description", "listed_at", "expires_at", "content_hash",
]

def load_jobs(path):
    df = pd.read_csv(path, dtype={"external_id":str})
    df = df[JOB_COLUMNS].astype(object)
    df = df.where(pd.notna(df),None)
    return df.to_dict("records")