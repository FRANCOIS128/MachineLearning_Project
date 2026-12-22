create schema if not exists audit;
create schema if not exists raw;
create schema if not exists vista;

create table if not exists audit.attempts (
    attempt_id bigint generated always as identity primary key,
    action text not null,
    release text, batch_id text, build_id text,
    started_at timestamptz not null default clock_timestamp(),
    finished_at timestamptz,
    status text not null default 'RUNNING',
    reason text,
    checks jsonb
);
create table if not exists audit.files (
    attempt_id bigint references audit.attempts,
    source_name text,
    sha256 text not null,
    size_bytes bigint not null,
    rows_read bigint not null,
    rows_written bigint not null,
    primary key (attempt_id, source_name)
);
create table if not exists audit.snapshots (
    batch_id text primary key,
    release text not null,
    attempt_id bigint unique not null references audit.attempts
);
create table if not exists audit.builds (
    build_id text primary key,
    batch_id text not null references audit.snapshots,
    logic_hash text not null,
    created_at timestamptz not null default clock_timestamp(),
    status text not null check (status in ('BUILDING','BUILT','CHECKED','PUBLISHED','FAILED'))
);
create table if not exists audit.publication (
    singleton boolean primary key default true check(singleton),
    build_id text not null references audit.builds,
    published_at timestamptz not null default clock_timestamp()
);
create or replace view vista.current_batch as
    select batch_id, build_id, release, published_at
    from audit.publication join audit.builds using(build_id) join audit.snapshots using(batch_id);
create or replace view vista.current_files as
    select source_name, rows_read, rows_written, sha256
    from vista.current_batch join audit.snapshots using(batch_id)
    join audit.files using(attempt_id);
