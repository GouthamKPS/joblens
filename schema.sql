create extension if not exists vector;

create table if not exists jobs (
  id               bigserial primary key,
  source           text not null,
  external_id      text not null,
  title            text not null,
  company_name     text,
  location         text,
  remote_allowed   boolean default false,
  experience_level text,
  work_type        text,
  salary_min       numeric,
  salary_max       numeric,
  pay_period       text,
  url              text,
  description      text not null,
  listed_at        timestamptz,
  expires_at       timestamptz,
  content_hash     text not null,
  created_at       timestamptz default now(),
  updated_at       timestamptz default now(),
  unique (source, external_id)
);

create table if not exists job_chunks (
  id              bigserial primary key,
  job_id          bigint not null references jobs(id) on delete cascade,
  chunk_index     int not null,
  content         text not null,          
  embedding       vector(384),
  tsv             tsvector generated always as (to_tsvector('english', content)) stored,
  unique (job_id, chunk_index)
);

create index if not exists job_chunks_job_id_idx on job_chunks (job_id);
create index if not exists job_chunks_tsv_idx on job_chunks using gin (tsv);
create index if not exists jobs_filters_idx on jobs (experience_level, remote_allowed);