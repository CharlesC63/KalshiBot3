#!/bin/bash
# KalshiBot 3.0 — EC2 Setup Script
# Run this on the EC2 instance after SSH'ing in:
#   chmod +x setup_ec2.sh && ./setup_ec2.sh
set -euo pipefail

echo "=========================================="
echo " KalshiBot 3.0 — EC2 Setup"
echo "=========================================="

# --- 1. System packages ---
echo "[1/7] Updating system packages..."
sudo apt-get update -qq
sudo apt-get upgrade -y -qq
sudo apt-get install -y -qq python3.12 python3.12-venv python3.12-dev python3-pip \
    git curl libeccodes-dev build-essential

# --- 2. Clone repo ---
echo "[2/7] Cloning KalshiBot3..."
cd /home/ubuntu
if [ -d "KalshiBot3" ]; then
    echo "  Repo exists, pulling latest..."
    cd KalshiBot3 && git pull && cd ..
else
    git clone https://github.com/CharlesC63/KalshiBot3.git
fi
cd KalshiBot3

# --- 3. Python virtual environment ---
echo "[3/7] Setting up Python venv..."
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel -q
pip install -e ".[dev]" -q
echo "  Installed $(pip list 2>/dev/null | wc -l) packages"

# --- 4. Create .env (EDIT THIS!) ---
echo "[4/7] Creating .env file..."
if [ ! -f .env ]; then
    cat > .env << 'ENVEOF'
KALSHI_API_KEY=9a6c2513-e61a-42fc-8fd8-769b12377d0a
KALSHI_API_SECRET_RSA="-----BEGIN RSA PRIVATE KEY-----
PASTE_YOUR_FULL_RSA_KEY_HERE
-----END RSA PRIVATE KEY-----"
OPEN_METEO_API_KEY=gD6vnQfpcWz2vLcL
DRY_RUN=False
LOG_LEVEL=INFO
ENVEOF
    echo "  *** .env created — YOU MUST paste your RSA key! ***"
    echo "  Run: nano .env"
else
    echo "  .env already exists, skipping."
fi

# --- 5. Create directories ---
echo "[5/7] Creating log/data dirs..."
mkdir -p logs data

# --- 6. Install systemd service ---
echo "[6/7] Installing systemd service..."
sudo cp deploy/kalshibot3.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable kalshibot3
echo "  Service installed and enabled (will start on boot)"

# --- 7. Install watchdog cron ---
echo "[7/7] Installing watchdog cron..."
chmod +x deploy/watchdog.sh
# Add cron job: run watchdog every 2 minutes
(crontab -l 2>/dev/null | grep -v "watchdog.sh"; echo "*/2 * * * * /home/ubuntu/KalshiBot3/deploy/watchdog.sh") | crontab -
echo "  Watchdog cron installed (every 2 min)"

echo ""
echo "=========================================="
echo " Setup Complete!"
echo "=========================================="
echo ""
echo " Next steps:"
echo "   1. Edit .env with your RSA private key:"
echo "      nano /home/ubuntu/KalshiBot3/.env"
echo ""
echo "   2. Test in DRY_RUN mode first:"
echo "      source .venv/bin/activate"
echo "      python scripts/run_bot.py --dry-run"
echo ""
echo "   3. When ready for live trading:"
echo "      sudo systemctl start kalshibot3"
echo "      sudo journalctl -u kalshibot3 -f"
echo ""
echo "   4. Monitor:"
echo "      tail -f logs/bot.log"
echo "      tail -f logs/watchdog.log"
echo "      curl localhost:8000/metrics"
echo ""
