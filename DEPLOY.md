# Server Deployment Guide

Tested on **Ubuntu 22.04 LTS** with Python 3.12. Steps are the same for any Debian-based distro.

---

## 1. System Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| CPU      | 4 cores | 8 cores     |
| RAM      | 8 GB    | 16 GB       |
| Disk     | 20 GB   | 40 GB       |
| GPU      | —       | NVIDIA GPU with 6 GB+ VRAM (optional but much faster) |
| OS       | Ubuntu 22.04 | Ubuntu 22.04 |
| Python   | 3.10+   | 3.12        |

---

## 2. Install System Dependencies

```bash
sudo apt update && sudo apt upgrade -y

sudo apt install -y \
    python3.12 python3.12-venv python3.12-dev \
    build-essential gcc g++ git curl \
    libglib2.0-0 libgl1 libsm6 libxext6 libxrender-dev \
    libssl-dev libffi-dev
```

---

## 3. Create App User & Directory

```bash
# Create a dedicated user (no login shell, for security)
sudo useradd --system --create-home --shell /bin/bash imageai

# Create the app directory
sudo mkdir -p /opt/imageai
sudo chown imageai:imageai /opt/imageai
```

---

## 4. Copy Project Files

From your local machine:

```bash
scp -r /local/path/ImageAi/* your_user@your_server:/opt/imageai/
```

Or clone from git:

```bash
sudo -u imageai git clone https://github.com/your-repo/ImageAi.git /opt/imageai
```

---

## 5. Set Up Python Virtual Environment

```bash
cd /opt/imageai

sudo -u imageai python3.12 -m venv venv
sudo -u imageai venv/bin/pip install --upgrade pip
```

### CPU-only server (no GPU)

```bash
sudo -u imageai venv/bin/pip install \
    torch==2.4.1+cpu torchvision==0.19.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Use --extra-index-url so pip resolves torch==2.4.1 against the CPU wheel
# index and does not pull the default CUDA build from PyPI.
sudo -u imageai venv/bin/pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
```

### GPU server (NVIDIA CUDA 12.1)

```bash
# First verify CUDA is installed
nvidia-smi

sudo -u imageai venv/bin/pip install \
    torch==2.4.1+cu121 torchvision==0.19.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

sudo -u imageai venv/bin/pip install -r requirements.txt
```

---

## 6. Configure Environment

```bash
sudo -u imageai cp /opt/imageai/.env.example /opt/imageai/.env   # if you have one
sudo nano /opt/imageai/.env
```

Minimum required settings:

```env
MODEL_ID=runwayml/stable-diffusion-v1-5
HF_TOKEN=hf_your_token_here
ENABLE_NUDITY_FILTER=true
NUDITY_THRESHOLD=0.5
```

Secure the file so only the app user can read it:

```bash
sudo chmod 600 /opt/imageai/.env
sudo chown imageai:imageai /opt/imageai/.env
```

---

## 7. Test Run (before setting up the service)

```bash
cd /opt/imageai
sudo -u imageai venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
```

Visit `http://your_server_ip:8000/health` — you should see `"status": "ok"`.

Press `Ctrl+C` to stop, then proceed to set up the background service.

---

## 8. Create a systemd Service (runs on boot, auto-restarts on crash)

```bash
sudo nano /etc/systemd/system/imageai.service
```

Paste the following:

```ini
[Unit]
Description=ImageAI Stable Diffusion API
After=network.target

[Service]
Type=simple
User=imageai
Group=imageai
WorkingDirectory=/opt/imageai
EnvironmentFile=/opt/imageai/.env
ExecStart=/opt/imageai/venv/bin/uvicorn main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --timeout-keep-alive 75
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal
SyslogIdentifier=imageai

# Security hardening
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable imageai
sudo systemctl start imageai

# Check status
sudo systemctl status imageai

# Watch live logs
sudo journalctl -u imageai -f
```

---

## 9. (Optional) Expose via Nginx Reverse Proxy

Install Nginx:

```bash
sudo apt install -y nginx
sudo nano /etc/nginx/sites-available/imageai
```

Paste:

```nginx
server {
    listen 80;
    server_name your_domain_or_ip;

    client_max_body_size 20M;

    location / {
        proxy_pass         http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header   Host $host;
        proxy_set_header   X-Real-IP $remote_addr;
        proxy_set_header   X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 300s;    # long timeout for image generation
        proxy_send_timeout 300s;
    }
}
```

Enable the config:

```bash
sudo ln -s /etc/nginx/sites-available/imageai /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

---

## 10. (Optional) HTTPS with Let's Encrypt

```bash
sudo apt install -y certbot python3-certbot-nginx
sudo certbot --nginx -d your_domain.com
```

---

## 11. Updating the App

```bash
# Pull latest code
cd /opt/imageai
sudo -u imageai git pull

# Install any new dependencies
sudo -u imageai venv/bin/pip install -r requirements.txt

# Restart the service
sudo systemctl restart imageai
```

---

## 12. Useful Commands

| Task | Command |
|------|---------|
| Start service | `sudo systemctl start imageai` |
| Stop service | `sudo systemctl stop imageai` |
| Restart service | `sudo systemctl restart imageai` |
| View live logs | `sudo journalctl -u imageai -f` |
| View last 100 log lines | `sudo journalctl -u imageai -n 100` |
| Check health | `curl http://localhost:8000/health` |
