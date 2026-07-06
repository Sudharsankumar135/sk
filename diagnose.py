import sys
import traceback

print("=== BLACK HOLE SIMULATION DIAGNOSTIC TOOL ===")
print(f"Python Version: {sys.version}")

try:
    import numpy as np
    print(f"NumPy Version: {np.__version__}")
except ImportError:
    print("ERROR: NumPy is NOT installed. Run: pip install numpy")

try:
    import taichi as ti
    print(f"Taichi Version: {ti.__version__}")
    try:
        ti.init(arch=ti.gpu)
        print("Taichi GPU Backend: Success (CUDA/Vulkan/OpenGL)")
    except Exception as e:
        print(f"WARNING: GPU initialization failed: {e}")
        print("Attempting CPU fallback...")
        try:
            ti.init(arch=ti.cpu)
            print("Taichi CPU Backend: Success")
        except Exception as e2:
            print(f"ERROR: CPU fallback also failed: {e2}")
except ImportError:
    print("ERROR: Taichi is NOT installed. Run: pip install taichi")

print("\nCOMMON WINDOW / GRAPHICS ERRORS:")
print("1. GLFW Error / OpenGL driver error: Ensure you are running the script in a standard Windows terminal (PowerShell/CMD), NOT inside WSL or a headless SSH session.")
print("2. Ensure your graphics drivers (NVIDIA, AMD, Intel) are fully updated.")
print("=============================================")
