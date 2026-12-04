# Supabase setup for game requests

Lodestone accesses Supabase only from FastAPI. Do not add a Supabase key to
Vercel, `frontend/.env`, or any variable prefixed with `VITE_`.

## Create the table

1. Create a Supabase project.
2. Open **SQL Editor** in the Supabase dashboard.
3. Run the contents of
   `supabase/migrations/20261203000000_create_game_addition_requests.sql`.

The migration enables row-level security, removes access from the public
`anon` and `authenticated` roles, and grants access only to `service_role`.

## Configure FastAPI

From the Supabase project **Connect** dialog, copy the Project URL and create or
copy a server-side secret key beginning with `sb_secret_`. Add these only to
the Render API service:

```text
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SECRET_KEY=sb_secret_...
```

After saving the variables, redeploy the Render service. `/health` reports
`"addition_store_configured": true` when both values are present.

For local PowerShell development, set the variables only for the current
terminal before starting Uvicorn:

```powershell
$env:SUPABASE_URL="https://your-project.supabase.co"
$env:SUPABASE_SECRET_KEY="sb_secret_..."
python -m uvicorn backend.app:app --reload
```

## Moderate requests

New requests have status `pending` and are not returned to the public list.
Review rows in Supabase's Table Editor. To approve one, set `status` to
`approved` and `reviewed_at` to the current timestamp in the same edit. To
decline one, set `status` to `rejected`.

Never commit the secret key. If it is exposed, rotate it immediately in
Supabase and update Render.

