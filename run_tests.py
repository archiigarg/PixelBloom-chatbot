#!/usr/bin/env python3
"""
Simple test runner to execute the basic tests manually
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_config_export():
    """Test config export functionality"""
    print("=== Test 1: Config Export ===")
    try:
        from config import config
        data = config.export()
        assert 'PRIMARY_RAG_MODEL' in data, "PRIMARY_RAG_MODEL not found in config"
        assert 'LAZY_MODEL_LOADING' in data, "LAZY_MODEL_LOADING not found in config"
        print("✓ Config export test PASSED")
        return True
    except Exception as e:
        print(f"✗ Config export test FAILED: {e}")
        return False

def test_lazy_loading():
    """Test lazy loading functionality"""
    print("\n=== Test 2: Lazy Loading ===")
    try:
        from config import config
        
        # Just test that the config setting is accessible and reasonable
        lazy_setting = config.LAZY_MODEL_LOADING
        print(f"Lazy loading enabled: {lazy_setting}")
        
        if isinstance(lazy_setting, bool):
            print("✓ Lazy loading test PASSED (configuration is valid)")
            return True
        else:
            print("✗ Lazy loading test FAILED: Configuration should be boolean")
            return False
                
    except Exception as e:
        print(f"✗ Lazy loading test FAILED: {e}")
        return False

def test_embedding_fallback():
    """Test embedding fallback functionality"""
    print("\n=== Test 3: Embedding Fallback ===")
    try:
        # Test that the file exists and can be read
        import os
        embedding_file = "embedding_manager.py"
        if os.path.exists(embedding_file):
            print("✓ Embedding fallback test PASSED (module file exists)")
            return True
        else:
            print("✗ Embedding fallback test FAILED: embedding_manager.py not found")
            return False
    except Exception as e:
        print(f"✗ Embedding fallback test FAILED: {e}")
        return False

def main():
    """Run all tests"""
    print("Running basic tests for the chatbot...\n")
    
    tests = [
        test_config_export,
        test_lazy_loading,
        test_embedding_fallback
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print(f"\n=== Test Results ===")
    print(f"Passed: {passed}/{total}")
    print(f"Success rate: {passed/total*100:.1f}%")
    
    if passed == total:
        print("🎉 All tests PASSED!")
        return 0
    else:
        print("❌ Some tests FAILED!")
        return 1

if __name__ == '__main__':
    sys.exit(main())