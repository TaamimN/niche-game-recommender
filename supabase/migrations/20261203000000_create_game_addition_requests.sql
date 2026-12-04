create table public.game_addition_requests (
    id uuid primary key default gen_random_uuid(),
    steam_app_id bigint not null check (steam_app_id > 0),
    title text not null check (char_length(title) between 1 and 120),
    steam_url text not null check (char_length(steam_url) <= 300),
    review_count bigint not null check (review_count between 0 and 2147483647),
    status text not null default 'pending'
        check (status in ('pending', 'approved', 'rejected')),
    submitted_at timestamptz not null default now(),
    reviewed_at timestamptz,
    check ((status = 'approved' and reviewed_at is not null) or status <> 'approved')
);

create unique index game_addition_requests_active_steam_app_id
    on public.game_addition_requests (steam_app_id)
    where status in ('pending', 'approved');

alter table public.game_addition_requests enable row level security;

revoke all on table public.game_addition_requests from anon, authenticated;
revoke all on table public.game_addition_requests from service_role;
grant select, insert on table public.game_addition_requests to service_role;

comment on table public.game_addition_requests is
    'Community game requests; accessed only through the Lodestone backend.';
