#!/bin/bash
# =============================================================
# PhishShield AI — VPS Deployment Script
# Run as 'kunal' user (uses sudo only where necessary)
# Usage: bash deploy.sh
# =============================================================

set -e  # Exit on any error

APP_DIR="/home/kunal/phishshield-ai"
LOG_DIR="/home/kunal/phishshield-ai/logs"
SERVICE_NAME="phishshield"
PYTHON_VERSION="3.12"

echo "====================================================="
echo "  PhishShield AI Deployment (kunal user)"
echo "====================================================="

# 1. System update (needs sudo)
echo "[1/9] Updating system packages..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-venv \
    python${PYTHON_VERSION}-dev \
    python3-pip \
    nginx \
    curl

echo "  Python version: $(python${PYTHON_VERSION} --version)"

# 2. Create app directory in kunal's home (no sudo needed)
echo "[2/9] Setting up app directory..."
mkdir -p "$APP_DIR"
mkdir -p "$LOG_DIR"

# 3. Copy files from current directory
echo "[3/9] Copying project files..."
cp api.py "$APP_DIR/"
cp feature_extractor.py "$APP_DIR/"
cp requirements.txt "$APP_DIR/"
cp advanced_phishing_model.pkl "$APP_DIR/"

# 4. Create isolated Python virtual environment
echo "[4/9] Creating Python ${PYTHON_VERSION} virtual environment..."
python${PYTHON_VERSION} -m venv "$APP_DIR/venv"

# 5. Install exact dependencies
echo "[5/9] Installing dependencies (may take a minute)..."
"$APP_DIR/venv/bin/pip" install --upgrade pip -q
# setuptools + wheel MUST be installed first on Python 3.12 (pkg_resources fix)
"$APP_DIR/venv/bin/pip" install --upgrade setuptools wheel -q
"$APP_DIR/venv/bin/pip" install -r "$APP_DIR/requirements.txt" -q

echo "  Installed packages:"
"$APP_DIR/venv/bin/pip" show scikit-learn joblib pandas flask gunicorn | grep -E "^(Name|Version):"

# 6. Verify model loads correctly
echo "[6/9] Verifying model loads without errors..."
"$APP_DIR/venv/bin/python" - <<EOF
import joblib, sys
try:
    path = "$APP_DIR/advanced_phishing_model.pkl"
    data = joblib.load(path)
    assert 'model' in data and 'tfidf_vectorizer' in data
    print("  ✅  Model loaded successfully!")
    print(f"  Model type: {type(data['model']).__name__}")
except Exception as e:
    print(f"  ❌  Model load FAILED: {e}")
    sys.exit(1)
EOF

# 7. Permissions
echo "[7/9] Setting file permissions..."
chmod 750 "$APP_DIR"
chmod 640 "$APP_DIR/advanced_phishing_model.pkl"

# 8. Install systemd user service (no sudo needed for --user services)
echo "[8/9] Installing systemd user service..."
mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=PhishShield AI Flask API
After=network.target

[Service]
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/venv/bin/gunicorn \
    --workers 2 \
    --bind 127.0.0.1:5000 \
    --timeout 120 \
    --log-level info \
    --access-logfile $LOG_DIR/access.log \
    --error-logfile $LOG_DIR/error.log \
    api:app
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

# Enable lingering so service survives logout
sudo loginctl enable-linger kunal

systemctl --user daemon-reload
systemctl --user enable "$SERVICE_NAME"
systemctl --user restart "$SERVICE_NAME"
sleep 3

if systemctl --user is-active --quiet "$SERVICE_NAME"; then
    echo "  ✅  Service is running!"
else
    echo "  ❌  Service failed to start. Check: journalctl --user -u ${SERVICE_NAME} -n 50"
    exit 1
fi

# 9. Configure Nginx (needs sudo)
echo "[9/9] Configuring Nginx reverse proxy..."
sudo cp nginx-phishshield.conf /etc/nginx/sites-available/phishshield
sudo ln -sf /etc/nginx/sites-available/phishshield /etc/nginx/sites-enabled/phishshield
sudo nginx -t && sudo systemctl reload nginx

echo ""
echo "====================================================="
echo "  ✅  Deployment Complete!"
echo "====================================================="
echo ""
echo "  Test with:"
echo "  curl http://localhost:5000/health"
echo "  curl http://187.124.97.12/health"
echo ""
echo "  Logs:    tail -f $LOG_DIR/error.log"
echo "  Service: systemctl --user status $SERVICE_NAME"
echo ""
