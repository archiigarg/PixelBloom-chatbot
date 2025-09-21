#!/usr/bin/env python3
"""
Persistent Chatbot Launcher - Keeps running until manually stopped
"""

import os
import sys
import warnings
import signal
import subprocess
import time

# Suppress all warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['NUMPY_EXPERIMENTAL_ARRAY_FUNCTION'] = '0'

def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully"""
    print('\n👋 Shutting down chatbot...')
    sys.exit(0)

def main():
    print("🤖 LLMWare Chatbot - Persistent Launcher")
    print("=" * 50)
    
    # Set up signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    
    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    print("🔧 Setting up environment...")
    
    # Suppress numpy warnings
    try:
        import numpy as np
        np.seterr(all='ignore')
        print("✅ Numpy warnings suppressed")
    except:
        print("⚠️ Numpy not available")
    
    print("🌐 Starting Streamlit server...")
    print("📂 Your chatbot will be available at: http://localhost:8501")
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 50)
    
    # Start streamlit in a persistent way
    try:
        while True:
            try:
                # Use Popen to start the process but keep this script running
                process = subprocess.Popen([
                    sys.executable,
                    "-W", "ignore",
                    "-m", "streamlit", 
                    "run", 
                    "chatbot_ui.py",
                    "--server.headless=false",
                    "--server.runOnSave=false",
                    "--server.address=localhost",
                    "--server.port=8501"
                ], 
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
                )
                
                # Monitor the process and display clean output
                for line in process.stdout:
                    line = line.strip()
                    if line and not any(warning in line.lower() for warning in [
                        'mingw-w64', 'experimental', 'crashes are to be expected',
                        'numpy developers', 'runtimewarning', 'invalid value encountered',
                        'frozen importlib', 'epsneg_f128', 'tiny_f128', 'smallest_subnormal'
                    ]):
                        print(line)
                
                # Wait for process to complete
                return_code = process.wait()
                
                if return_code != 0:
                    print(f"⚠️ Streamlit exited with code {return_code}")
                    print("🔄 Restarting in 3 seconds...")
                    time.sleep(3)
                else:
                    break
                    
            except subprocess.SubprocessError as e:
                print(f"❌ Error starting streamlit: {e}")
                print("🔄 Retrying in 5 seconds...")
                time.sleep(5)
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                break
                
    except KeyboardInterrupt:
        print("\n👋 Shutting down chatbot...")
        if 'process' in locals() and process.poll() is None:
            process.terminate()
            process.wait()

if __name__ == "__main__":
    main()