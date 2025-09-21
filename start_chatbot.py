#!/usr/bin/env python3
"""
Chatbot Launcher with Numpy Warning Suppression

This script launches the chatbot while suppressing the problematic numpy warnings
that cause crashes on Python 3.13.
"""

import os
import sys
import warnings

# Suppress all numpy warnings before any imports
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# Suppress numpy specific warnings
import numpy as np
np.seterr(all='ignore')

# Set environment variables to suppress warnings
os.environ['NUMPY_EXPERIMENTAL_ARRAY_FUNCTION'] = '0'

# Now safely import and run streamlit
if __name__ == "__main__":
    import subprocess
    
    print("🤖 Starting LLMWare Chatbot with numpy warning suppression...")
    print("🔇 Numpy warnings suppressed for stability")
    
    # Launch streamlit with suppressed warnings
    cmd = [
        sys.executable, 
        "-W", "ignore",  # Suppress all warnings
        "-m", "streamlit", 
        "run", 
        "chatbot_ui.py",
        "--server.headless", "true",
        "--server.enableCORS", "false",
        "--server.enableXsrfProtection", "false"
    ]
    
    try:
        # Run streamlit with suppressed output for numpy warnings
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # Filter and display output, hiding numpy warnings
        for line in process.stdout:
            line = line.strip()
            if line and not any(warning in line.lower() for warning in [
                'mingw-w64', 'experimental', 'crashes are to be expected',
                'numpy developers', 'runtimewarning', 'invalid value encountered',
                'frozen importlib', 'epsneg_f128', 'tiny_f128', 'smallest_subnormal'
            ]):
                print(line)
        
        process.wait()
        
    except KeyboardInterrupt:
        print("\n👋 Chatbot stopped by user")
        if process:
            process.terminate()
    except Exception as e:
        print(f"❌ Error starting chatbot: {e}")
        sys.exit(1)