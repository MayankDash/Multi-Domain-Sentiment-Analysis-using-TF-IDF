#!/usr/bin/env python3
"""
Cross-platform unified runner for Text Mining Dashboard
Works on macOS, Linux, and Windows
Usage: python run_project.py
"""

import os
import sys
import subprocess
import time
import platform
import signal
from pathlib import Path

# Detect OS
SYSTEM = platform.system()
IS_WINDOWS = SYSTEM == "Windows"
PROJECT_ROOT = Path(__file__).parent.absolute()

# Colors (disabled on Windows)
if IS_WINDOWS:
    GREEN = YELLOW = BLUE = RESET = ""
else:
    GREEN = "\033[0;32m"
    YELLOW = "\033[1;33m"
    BLUE = "\033[0;34m"
    RESET = "\033[0m"


def log_status(msg):
    print(f"{BLUE}[{time.strftime('%H:%M:%S')}]{RESET} {msg}")


def log_success(msg):
    print(f"{GREEN}✓ {msg}{RESET}")


def log_warning(msg):
    print(f"{YELLOW}⚠ {msg}{RESET}")


def run_command(cmd, shell=True, capture=False):
    """Run a shell command"""
    try:
        result = subprocess.run(
            cmd,
            shell=shell,
            capture_output=capture,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        return result.returncode == 0, result
    except Exception as e:
        return False, str(e)


def setup_backend():
    """Set up Python virtual environment and dependencies"""
    log_status("Setting up backend environment...")
    
    backend_dir = PROJECT_ROOT / "backend"
    venv_dir = backend_dir / (".venv" if not IS_WINDOWS else "venv")
    
    # Create venv if not exists
    if not venv_dir.exists():
        log_warning("Virtual environment not found. Creating...")
        run_command(f'"{sys.executable}" -m venv {venv_dir}')
    
    # Determine pip path
    if IS_WINDOWS:
        pip_cmd = venv_dir / "Scripts" / "pip"
        activate_cmd = venv_dir / "Scripts" / "activate.bat"
    else:
        pip_cmd = venv_dir / "bin" / "pip"
        activate_cmd = venv_dir / "bin" / "activate"
    
    # Install dependencies
    log_status("Installing backend dependencies...")
    reqs_file = backend_dir / "requirements.txt"
    
    if reqs_file.exists():
        run_command(f'"{pip_cmd}" install -q --upgrade pip')
        run_command(f'"{pip_cmd}" install -q -r "{reqs_file}"')
    else:
        # Fallback to key packages
        packages = "fastapi uvicorn pandas scikit-learn python-multipart"
        run_command(f'"{pip_cmd}" install -q {packages}')
    
    log_success("Backend setup complete")
    return str(venv_dir)


def setup_frontend():
    """Set up Node.js dependencies"""
    log_status("Setting up frontend environment...")
    
    frontend_dir = PROJECT_ROOT / "frontend"
    node_modules = frontend_dir / "node_modules"
    
    if not node_modules.exists():
        log_warning("Node modules not found. Installing...")
        cwd = str(frontend_dir)
        run_command("npm install --legacy-peer-deps", shell=not IS_WINDOWS)
    
    log_success("Frontend setup complete")


def build_frontend():
    """Build frontend with Vite"""
    log_status("Building frontend...")
    
    frontend_dir = PROJECT_ROOT / "frontend"
    result = subprocess.run(
        "npm run build",
        shell=True,
        cwd=str(frontend_dir),
        capture_output=True,
        text=True,
    )
    
    if result.returncode == 0:
        log_success("Frontend built successfully")
    else:
        log_warning(f"Frontend build returned code {result.returncode}")


def start_backend(venv_dir):
    """Start FastAPI backend"""
    log_status("Starting backend (FastAPI on port 8000)...")
    
    if IS_WINDOWS:
        activate = str(Path(venv_dir) / "Scripts" / "activate.bat")
        cmd = f'cmd /c "{activate}" && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000'
    else:
        activate = str(Path(venv_dir) / "bin" / "activate")
        cmd = f'. "{activate}" && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000'
    
    backend_dir = PROJECT_ROOT / "backend"
    process = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(backend_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    
    time.sleep(2)
    return process


def start_frontend():
    """Start Vite dev server"""
    log_status("Starting frontend (Vite on port 5173)...")
    
    frontend_dir = PROJECT_ROOT / "frontend"
    process = subprocess.Popen(
        "npm run dev",
        shell=True,
        cwd=str(frontend_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    
    time.sleep(3)
    return process


def check_service(url, name):
    """Check if service is running"""
    try:
        import urllib.request
        urllib.request.urlopen(url, timeout=2)
        log_success(f"{name} is running ✓")
        return True
    except Exception:
        log_warning(f"{name} health check failed (may still be starting)")
        return False


def main():
    print("=" * 50)
    print("Text Mining & Sentiment Analysis System")
    print("=" * 50)
    print("")
    
    try:
        # Setup
        print()
        venv_dir = setup_backend()
        setup_frontend()
        build_frontend()
        
        # Start services
        print()
        print("=" * 50)
        print("Starting services...")
        print("=" * 50)
        print()
        
        backend_proc = start_backend(venv_dir)
        frontend_proc = start_frontend()
        
        # Health checks
        time.sleep(1)
        check_service("http://127.0.0.1:8000/api/health", "Backend")
        check_service("http://127.0.0.1:5173", "Frontend")
        
        # Success message
        print()
        print("=" * 50)
        print(f"{GREEN}✓ System is running!{RESET}")
        print("=" * 50)
        print()
        print(f"Frontend:  http://127.0.0.1:5173")
        print(f"Backend:   http://127.0.0.1:8000")
        print(f"API Docs:  http://127.0.0.1:8000/docs")
        print()
        print(f"Backend PID:  {backend_proc.pid}")
        print(f"Frontend PID: {frontend_proc.pid}")
        print()
        print("Press Ctrl+C to stop both services")
        print()
        
        # Keep running
        def signal_handler(sig, frame):
            print("\n" + "=" * 50)
            log_status("Stopping services...")
            backend_proc.terminate()
            frontend_proc.terminate()
            time.sleep(1)
            backend_proc.kill()
            frontend_proc.kill()
            log_success("Services stopped")
            print("=" * 50)
            sys.exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        
        # Wait for processes
        backend_proc.wait()
        frontend_proc.wait()
    
    except Exception as e:
        print(f"{YELLOW}Error: {e}{RESET}")
        sys.exit(1)


if __name__ == "__main__":
    main()
