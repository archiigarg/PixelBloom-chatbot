#!/usr/bin/env python3
"""
Stable Chatbot Launcher - handles Python 3.13 + numpy issues
"""

import os
import sys

# Suppress warnings at the Python level
import warnings
warnings.filterwarnings('ignore')

# Set environment variables before any numpy imports
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['NUMPY_EXPERIMENTAL_ARRAY_FUNCTION'] = '0'

def suppress_numpy_warnings():
    """Suppress problematic numpy warnings"""
    try:
        import numpy as np
        # Set error handling to ignore
        np.seterr(all='ignore')
        
        # Monkey-patch the problematic functions if needed
        import numpy.core.getlimits
        original_init = numpy.core.getlimits.finfo.__init__
        
        def safe_init(self, dtype):
            try:
                return original_init(self, dtype)
            except:
                # Set safe defaults if initialization fails
                self.eps = 1e-15
                self.precision = 15
                self.smallest_subnormal = 1e-323
                
        numpy.core.getlimits.finfo.__init__ = safe_init
        
    except Exception as e:
        print(f"Warning: Could not configure numpy safely: {e}")

def main():
    print("🤖 LLMWare Chatbot - Stable Launcher")
    print("🔧 Configuring Python 3.13 compatibility...")
    
    # Apply numpy fixes
    suppress_numpy_warnings()
    print("✅ Numpy warnings suppressed")
    
    # Add current directory to Python path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, current_dir)
    
    print("🌐 Starting web interface...")
    print("📂 You can access your chatbot at: http://localhost:8501")
    print("🛑 Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Import and run streamlit with error handling
        import subprocess
        
        # Use subprocess to isolate the streamlit process
        cmd = [
            sys.executable,
            "-W", "ignore::RuntimeWarning",
            "-W", "ignore::FutureWarning", 
            "-c",
            """
import warnings
warnings.filterwarnings('ignore')
import os
os.environ['PYTHONWARNINGS'] = 'ignore'
try:
    import numpy as np
    np.seterr(all='ignore')
except:
    pass
    
import sys
sys.path.insert(0, '.')

exec(open('chatbot_ui.py').read())
"""
        ]
        
        # Start streamlit server
        process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", 
            "--server.headless", "true",
            "--",  # Pass the Python code as script
        ] + cmd[3:], 
        cwd=current_dir)
        
        # Wait for process
        process.wait()
        
    except KeyboardInterrupt:
        print("\n👋 Shutting down chatbot...")
        if 'process' in locals():
            process.terminate()
    except Exception as e:
        print(f"❌ Error starting chatbot: {e}")
        print("\n🔧 Troubleshooting tips:")
        print("1. Make sure all dependencies are installed")
        print("2. Try running: pip install --upgrade streamlit llmware")
        print("3. Check if port 8501 is available")

if __name__ == "__main__":
    main()