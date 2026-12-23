# Put PayFence online for free

This uses [Render](https://render.com), which reads `render.yaml` and sets up the site. It takes about 15 minutes, most of it waiting.

1. Get a key from [Nebius Token Factory](https://tokenfactory.nebius.com).
2. On Render, choose **New**, then **Blueprint**, and pick the repository `payfence-nebius`.
3. Render asks for `NEBIUS_API_KEY`. Paste the key.
4. Choose **Apply** and wait for the first build. The site's address looks like `https://payfence-nebius.onrender.com`.

## Check it

- `/api/health` says `"ok": true` and names the AI model, or `scripted` if there is no key.
- On the Attack it page, a run with an open model finishes within a minute.
- After that run, **Check this order from a picture** shows the checkout page and what Nemotron read.

## What it costs

The site itself is free. The AI isn't, but one shopping trip is about four short requests and one picture is a single request, so each costs well under a cent. The site stops at 8 live runs a minute and 150 a day. Change `LIVE_RUNS_PER_MINUTE` and `LIVE_RUNS_PER_DAY` to suit your credits. When the limit is used up, the site plays a recording or uses the scripted agent, and says so.

## Limits to know about

- A free site falls asleep after 15 minutes without visitors and takes about a minute to wake up. Open it yourself before you show it to anyone.
- Limits are counted in memory, so they reset when the app restarts, and they only work with one copy of the app running.
- Orders are kept in a file inside the container, so they're gone after a restart. To keep them, set `DATABASE_URL` to a `postgresql://` address.

## The tester page

It needs `STUDY_CODE`, `ADMIN_KEY` and a database that lasts. The first version of the site has all three, so testers go there. [Its guide](https://github.com/Aiman-D/payfence/blob/main/docs/deploy.md) explains how to invite them and save their answers.
