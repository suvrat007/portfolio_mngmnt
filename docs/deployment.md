# Deployment

## Why not Vercel

Vercel runs serverless functions and static sites. Streamlit is neither: it is a
long-lived Tornado process that holds an open **WebSocket** to every connected
browser for the whole session, and keeps that session's state in the server's
memory.

A serverless function is invoked, returns a response, and is torn down. There is
nowhere for the socket to live between invocations and nowhere for
`st.session_state` to persist, so widget interactions do not survive. The
"Streamlit on Vercel" recipes that circulate get the first paint to render and
then break as soon as you move a slider.

The same reasoning rules out Netlify and GitHub Pages. What this app needs is a
**persistent process**, which is a different product category.

## Recommended: Streamlit Community Cloud

Free, purpose-built, and deploys straight from the GitHub repo.

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **Create app** → **Deploy a public app from GitHub**.
3. Repository `suvrat007/portfolio_mngmnt`, branch `main`, main file `app.py`.
4. Under **Advanced settings**, set Python version to **3.11** or **3.12**.
5. Deploy. First build takes a few minutes while it installs the requirements.

You get a URL of the form `https://<name>.streamlit.app` that anyone can open.

### What happens on that host

| Concern | Behaviour |
|---|---|
| C++ core | Not built — no compiler in the image. The app runs on the NumPy kernels and the header badge says so. |
| Filesystem | Writable, but reset on every restart. The parquet lake rebuilds itself; it is a cache. |
| Provider blocked | Yahoo throttles datacenter IPs. The app seeds from `sample_data/` and still renders, with the vintage shown. |
| Memory | ~1 GB. The default universe uses a small fraction of it. |

## Alternatives, if you want the C++ core live

Any platform that runs a container will build the native core during the image
build, so the header badge reads "C++ core" instead of "NumPy core".

| Platform | Notes |
|---|---|
| **Hugging Face Spaces** | Free, first-class Streamlit support, good for a portfolio link. |
| **Render** / **Railway** | Free tier sleeps when idle; wakes on the first request. |
| **Google Cloud Run** | Scales to zero. Read-only filesystem outside `/tmp` — set `QUANTFOLIO_DATA_DIR=/tmp/quantfolio`. |
| **Fly.io** | Persistent volumes available if you want the lake to survive restarts. |

A `Dockerfile` is included and builds the native core, so all of the above are a
push away.

## Configuration

| Variable | Purpose |
|---|---|
| `QUANTFOLIO_DATA_DIR` | Where the parquet lake lives. Point it at writable scratch space on hosts with a read-only filesystem. |
| `QUANTFOLIO_ENGINE` | `auto` (default), `native`, or `numpy`. Asking for `native` when it is not built raises rather than degrading silently. |

## Notes on running this in public

- **The price cache is optional.** An unwritable filesystem disables it and
  reports the fact; it does not take the page down. There is a test for that.
- **`sample_data/` is committed on purpose.** It is the default universe over
  three years, ~240 KB, and it exists so a hosted demo has something real to
  draw when the provider refuses. The header always shows the data vintage, so a
  viewer can tell seeded data from a live fetch.
- **Yahoo Finance is not a source of record.** It is a scraped, unsupported
  endpoint with no SLA. That is fine for a demo and is why it sits behind the
  `PriceProvider` interface.
