# Server Setup Guide

Deploy the Calley voice worker on a Linux server (Ubuntu 22.04/24.04) with a fixed domain, HTTPS/WSS, and systemd. This replaces the laptop flow (`launch.sh` + quick tunnel).

## 1. Requirements

- Ubuntu 22.04+ VM, 2 vCPU / 4 GB RAM minimum (Silero VAD + Smart Turn run on CPU).
- A domain with an A record pointing to the server, for example `dripzen-admin.thecreatorpreneur.in`.
- Open inbound ports 80 and 443. Keep 7860 closed to the internet.
- API keys: Sarvam (required), OpenRouter, Gemini or OpenAI (one LLM), Twilio and/or Exotel.

## 2. System packages

```bash
sudo apt update && sudo apt install -y git curl build-essential ffmpeg libportaudio2 nginx certbot python3-certbot-nginx redis-server
curl -LsSf https://astral.sh/uv/install.sh | sh      # installs uv and uvx
source ~/.bashrc
```

**Other Linux (Amazon Linux, RHEL, Rocky, Alma):** replace `apt` with `dnf` and use these package names. Install certbot via `sudo dnf install -y certbot python3-certbot-nginx`.

```bash
sudo dnf install -y git curl gcc gcc-c++ make ffmpeg-free portaudio nginx redis
sudo systemctl enable --now redis nginx
```

On RHEL-family systems with SELinux enforcing, allow nginx to proxy: `sudo setsebool -P httpd_can_network_connect 1`. Use `firewall-cmd --permanent --add-service={http,https} && sudo firewall-cmd --reload` instead of `ufw`. The rest of the guide (systemd, nginx config, certbot) is identical.

## 3. Get the code and install

```bash
sudo useradd -m -s /bin/bash calley
sudo -iu calley
git clone <your-repo-url> pipecat && cd pipecat
uv sync --group dev --all-extras --no-extra gstreamer --no-extra local
```

Python 3.11+ is required; `uv` downloads one if the system version is older.

## 4. Configure

```bash
cp calley/env.example calley/.env
chmod 600 calley/.env
nano calley/.env
```

Set at least:

```env
SARVAM_API_KEY=...
LLM_MODEL=google/gemini-3.5-flash-lite
OPENROUTER_API_KEY=...

TELEPHONY_PROVIDER=twilio            # or exotel
TWILIO_ACCOUNT_SID=...
TWILIO_AUTH_TOKEN=...
TWILIO_FROM_NUMBER=+1...
PUBLIC_WS_URL=wss://dripzen-admin.thecreatorpreneur.in   # fixed domain, no trailing slash

REDIS_URL=redis://localhost:6379/0
CALLEY_CRM_BASE_URL=https://<your-crm>
CALLEY_CRM_API_KEY=...
```

Exotel also needs `EXOTEL_API_KEY`, `EXOTEL_API_TOKEN`, `EXOTEL_SID`, `EXOTEL_CALLER_ID`, `EXOTEL_APP_ID`. Set `SARVAM_MCP_ENABLED=true` only if `uvx` is on the service `PATH` (step 6).

Never commit `calley/.env`; it is gitignored.

## 5. Smoke test

```bash
.venv/bin/python -m calley.web_server
# in another shell
curl -I http://localhost:7860/
```

A `200` means the app runs. Stop it with Ctrl+C.

## 6. systemd service

Create `/etc/systemd/system/calley.service`:

```ini
[Unit]
Description=Calley voice worker
After=network.target redis-server.service

[Service]
User=calley
WorkingDirectory=/home/calley/pipecat
Environment=PATH=/home/calley/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/home/calley/pipecat/.venv/bin/python -m calley.web_server
Restart=always
RestartSec=3
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now calley
journalctl -u calley -f          # live logs
```

The app also writes logs and session JSON under `calley/data/`; back that directory up.

## 7. nginx + HTTPS

Create `/etc/nginx/sites-available/calley`:

```nginx
server {
    server_name dripzen-admin.thecreatorpreneur.in;

    location / {
        proxy_pass http://127.0.0.1:7860;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $remote_addr;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/calley /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d dripzen-admin.thecreatorpreneur.in
```

The `Upgrade` headers and long timeouts are required: calls are WebSockets and drop without them.

## 8. Firewall

```bash
sudo ufw allow OpenSSH && sudo ufw allow 'Nginx Full' && sudo ufw enable
```

Do not open 7860. Optionally bind the app to localhost only by changing `host="0.0.0.0"` to `host="127.0.0.1"` in `calley/web_server.py`.

## 9. Wire telephony

**Twilio** (inbound): in the Twilio console, set the number's voice webhook to `https://dripzen-admin.thecreatorpreneur.in/twilio/incoming`, HTTP POST. Outbound calls use the dial button in the console.

**Exotel**: point the Voicebot applet's WebSocket URL at `wss://dripzen-admin.thecreatorpreneur.in/ws/telephony/<session_id>`, and fill the `EXOTEL_*` variables.

## 10. Security: the console has no login

The web console and `/api/*` endpoints have no authentication in the code. Anyone who finds the URL can read sessions, start calls, and spend your Twilio/LLM credit. Before going live, do one of these:

- Basic auth in nginx for everything except `/twilio/incoming` and `/ws/telephony/`:

  ```nginx
  location / {
      auth_basic "Calley";
      auth_basic_user_file /etc/nginx/.htpasswd;   # sudo htpasswd -c /etc/nginx/.htpasswd admin
      # ...same proxy settings as above
  }
  location ~ ^/(twilio/incoming|ws/telephony/) {
      # ...same proxy settings, no auth_basic (Twilio/Exotel cannot log in)
  }
  ```

- Or restrict the console to your office IP (`allow x.x.x.x; deny all;`) or a VPN.

Also rotate any API key that has been pasted into chats, screenshots, or commits.

## 11. Verify

1. `curl -I https://dripzen-admin.thecreatorpreneur.in/` returns 200 (or 401 with basic auth).
2. Open the console, create a session, click **Test in Browser**; the agent should greet you.
3. Call the Twilio number; the agent should answer and a session "Inbound call +…" appears.
4. `journalctl -u calley -n 100` shows no LLM or Sarvam errors.

## 12. Operations

| Task | Command |
|---|---|
| Update | `cd ~/pipecat && git pull && uv sync --group dev --all-extras --no-extra gstreamer --no-extra local && sudo systemctl restart calley` |
| Restart | `sudo systemctl restart calley` |
| Logs | `journalctl -u calley -f` and `calley/data/logs/` |
| Renew TLS | automatic via certbot timer; test with `sudo certbot renew --dry-run` |

## 13. Troubleshooting

| Symptom | Fix |
|---|---|
| Call drops after 2–10 s, Twilio 31920/31922 | `PUBLIC_WS_URL` wrong or nginx missing WebSocket headers. Must be `wss://dripzen-admin.thecreatorpreneur.in`. Restart after editing `.env`. |
| 502 from nginx | Service down: `systemctl status calley`. |
| Greets then silent | LLM call failing; check logs for 401/403. Verify `LLM_MODEL` matches the key you set. |
| "Sarvam MCP ... failed" | `uvx` not on the service `PATH`; fix the `Environment=PATH=` line. |
| Redis warning | Start Redis (`systemctl start redis-server`) or ignore; it is optional. |
| High latency | Pick a server region near your callers and the Sarvam/LLM endpoints (India: Mumbai). |

## 14. Scaling notes

One process serves many concurrent calls, but VAD and turn detection use CPU. For heavy load, run more instances on different ports behind nginx `upstream` with `ip_hash`, and share state through Redis. Load test before launch.

## 15. Plesk (Linux) variant

Plesk already runs nginx, TLS and the domain. Run the app as a systemd service and let Plesk's nginx proxy to it.

1. **Domain and TLS:** Websites & Domains → add `dripzen-admin.thecreatorpreneur.in` → SSL/TLS Certificates → Let's Encrypt (tick "Secure the domain"). Do not install a separate nginx or certbot.
2. **Code:** Websites & Domains → Git → add repository `https://github.com/gappscstech/sarvam-proxy.git`, branch `main`, path e.g. `/httpdocs/pipecat`. Or SSH in and `git clone` it. Use "Pull updates" for later deploys.
3. **Install (SSH as the subscription user or root):** install `uv` (section 2), then in the repo run `uv sync --group dev --all-extras --no-extra gstreamer --no-extra local`. Install `redis-server` and `ffmpeg` with the OS package manager if missing.
4. **Config:** create `calley/.env` (section 4) and `chmod 600` it. Set `PUBLIC_WS_URL=wss://dripzen-admin.thecreatorpreneur.in`.
5. **Service:** create the systemd unit from section 6 as root, with `User=` set to the subscription's system user and `WorkingDirectory=` the repo path. `systemctl enable --now calley`.
6. **Proxy:** Websites & Domains → the domain → Apache & nginx Settings → "Additional nginx directives" (for HTTP and HTTPS), paste:

   ```nginx
   location / {
       proxy_pass http://127.0.0.1:7860;
       proxy_http_version 1.1;
       proxy_set_header Upgrade $http_upgrade;
       proxy_set_header Connection "upgrade";
       proxy_set_header Host $host;
       proxy_set_header X-Forwarded-For $remote_addr;
       proxy_set_header X-Forwarded-Proto $scheme;
       proxy_read_timeout 3600s;
       proxy_send_timeout 3600s;
   }
   ```

   Untick "Proxy mode" only if static-file handling interferes; keep "Smart static files processing" off.
7. **Protect the console (section 10):** Websites & Domains → Password-Protected Directories can't exempt `/twilio/incoming` and `/ws/telephony/`, so use nginx `auth_basic` blocks or an IP allowlist in the same directives box instead.
8. **Firewall:** Tools & Settings → Firewall: allow 80/443 only. Leave 7860 closed.
9. Continue at section 9 (telephony) and section 11 (verify).
