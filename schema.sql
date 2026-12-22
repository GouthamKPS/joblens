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