begin;

create table if not exists public.dictionary_entries (
    cache_key text primary key,
    word text not null,
    language text not null,
    schema_version integer not null,
    provider text not null,
    generated_at double precision not null,
    entry jsonb not null
);

-- Expand the original constraint in-place. Existing positive headwords retain their keys.
alter table public.dictionary_entries drop constraint if exists dictionary_entries_provider_check;
alter table public.dictionary_entries add constraint dictionary_entries_provider_check
    check (provider in ('freedictionaryapi', 'openai'));

alter table public.dictionary_entries enable row level security;
revoke all on table public.dictionary_entries from public, anon, authenticated;
grant select, insert, update on table public.dictionary_entries to service_role;

commit;
