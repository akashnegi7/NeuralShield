#!/bin/bash
# ═══════════════════════════════════════════════════════
# NeuralShield IDS — Setup & Run Script
# Usage:  chmod +x setup.sh && ./setup.sh
# ═══════════════════════════════════════════════════════

set -e
GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${CYAN}"
echo "  ███╗   ██╗███████╗██╗   ██╗██████╗  █████╗ ██╗     "
echo "  ████╗  ██║██╔════╝██║   ██║██╔══██╗██╔══██╗██║     "
echo "  ██╔██╗ ██║█████╗  ██║   ██║██████╔╝███████║██║     "
echo "  ██║╚██╗██║██╔══╝  ██║   ██║██╔══██╗██╔══██║██║     "
echo "  ██║ ╚████║███████╗╚██████╔╝██║  ██║██║  ██║███████╗"
echo "  ╚═╝  ╚═══╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝"
echo "                    NeuralShield IDS"
echo -e "${NC}"

# ─── Create directory structure ───
echo -e "${YELLOW}[1/5] Creating directories...${NC}"
mkdir -p dataset model static/charts backend templates

# ─── Install dependencies ───
echo -e "${YELLOW}[2/5] Installing Python dependencies...${NC}"
pip install -r requirements.txt --quiet

# ─── Check for dataset ───
echo -e "${YELLOW}[3/5] Checking dataset...${NC}"
if [ -f "dataset/KDDTrain+.txt" ]; then
  echo -e "${GREEN}  ✓ NSL-KDD dataset found${NC}"
else
  echo -e "  ⚠ NSL-KDD not found — synthetic data will be used"
  echo "  Download from: https://www.unb.ca/cic/datasets/nsl.html"
  echo "  Place KDDTrain+.txt and KDDTest+.txt in the dataset/ folder"
fi

# ─── Train model ───
echo -e "${YELLOW}[4/5] Training ANN model...${NC}"
cd backend
python train_model.py
cd ..

echo -e "${GREEN}  ✓ Model training complete${NC}"

# ─── Start server ───
echo -e "${YELLOW}[5/5] Starting Flask API...${NC}"
echo -e "${GREEN}"
echo "  ╔═══════════════════════════════════════╗"
echo "  ║   🚀 NeuralShield IDS is running!     ║"
echo "  ║   Backend : http://localhost:5000      ║"
echo "  ║   Frontend: Open templates/index.html  ║"
echo "  ╚═══════════════════════════════════════╝"
echo -e "${NC}"

cd backend
python app.py
