#!/bin/bash

##################################
# Text Mining Dashboard - Unified Run Script
# This script sets up and runs both backend and frontend
##################################

set -e  # Exit on error

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

echo "=========================================="
echo "Text Mining & Sentiment Intelligence System"
echo "=========================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print status messages
log_status() {
    echo -e "${BLUE}[$(date +'%H:%M:%S')]${NC} $1"
}

log_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

log_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

# ============ BACKEND SETUP ============
log_status "Setting up backend environment..."

if [ ! -d "backend/.venv" ]; then
    log_warning "Virtual environment not found. Creating..."
    cd backend
    python3 -m venv .venv
    cd ..
fi

# Activate venv and install dependencies
log_status "Installing backend dependencies..."
source backend/.venv/bin/activate
pip install -q --upgrade pip
pip install -q -r backend/requirements.txt 2>/dev/null || pip install -q fastapi uvicorn pandas scikit-learn python-multipart
deactivate

log_success "Backend setup complete"

# ============ FRONTEND SETUP ============
log_status "Setting up frontend environment..."

if [ ! -d "frontend/node_modules" ]; then
    log_warning "Node modules not found. Installing..."
    cd frontend
    npm install -q --legacy-peer-deps >/dev/null 2>&1 || npm install --legacy-peer-deps
    cd ..
fi

log_success "Frontend setup complete"

# ============ BUILD FRONTEND ============
log_status "Building frontend..."
cd frontend
npm run build -q >/dev/null 2>&1
cd ..
log_success "Frontend built successfully"

# ============ START SERVICES ============
echo ""
echo "=========================================="
echo "Starting services..."
echo "=========================================="
echo ""

# Start backend in background
log_status "Starting backend (FastAPI)..."
source backend/.venv/bin/activate
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level info &
BACKEND_PID=$!
deactivate
cd ..

sleep 2

# Health check for backend
if curl -s http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    log_success "Backend is running (PID: $BACKEND_PID)"
else
    log_warning "Backend health check failed. It may still be starting..."
fi

echo ""

# Start frontend in background
log_status "Starting frontend (Vite)..."
cd frontend
npm run dev &
FRONTEND_PID=$!
cd ..

sleep 3

# Health check for frontend
if curl -s http://127.0.0.1:5173 >/dev/null 2>&1; then
    log_success "Frontend is running (PID: $FRONTEND_PID)"
else
    log_warning "Frontend health check failed. It may still be loading..."
fi

echo ""
echo "=========================================="
echo -e "${GREEN}✓ System is running!${NC}"
echo "=========================================="
echo ""
echo "Frontend:  http://127.0.0.1:5173"
echo "Backend:   http://127.0.0.1:8000"
echo "API Docs:  http://127.0.0.1:8000/docs (Swagger UI)"
echo ""
echo "Backend PID:  $BACKEND_PID"
echo "Frontend PID: $FRONTEND_PID"
echo ""
echo "Press Ctrl+C to stop both services"
echo ""

# Keep the script running
wait $BACKEND_PID $FRONTEND_PID

# Cleanup on exit
trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo 'Services stopped.'" EXIT

exit 0
