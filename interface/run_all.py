import subprocess
import threading
import time
import sys
import os
from pathlib import Path

def run_fastapi():
    """Ejecuta el servidor FastAPI en segundo plano"""
    try:
        print("🚀 Iniciando FastAPI en http://127.0.0.1:8000...")
        subprocess.run([
            sys.executable, "-m", "uvicorn", 
            "api:app", 
            "--reload", 
            "--host", "0.0.0.0", 
            "--port", "8000"
        ], check=True)
    except KeyboardInterrupt:
        print("\n⏹️  FastAPI detenido")
    except Exception as e:
        print(f"❌ Error al iniciar FastAPI: {e}")

def run_streamlit():
    """Ejecuta Streamlit después de que FastAPI esté listo"""
    try:
        # Esperar a que FastAPI esté completamente iniciado
        time.sleep(5)
        print("🎨 Iniciando Streamlit en http://localhost:8501...")
        subprocess.run([
            sys.executable, "-m", "streamlit", 
            "run", "app.py"
        ], check=True)
    except KeyboardInterrupt:
        print("\n⏹️  Streamlit detenido")
    except Exception as e:
        print(f"❌ Error al iniciar Streamlit: {e}")

def check_requirements():
    """Verifica que los archivos necesarios existan"""
    current_dir = Path(__file__).parent
    api_file = current_dir / "api.py"
    app_file = current_dir / "app.py"
    
    if not api_file.exists():
        print(f"❌ No se encuentra el archivo: {api_file}")
        return False
    
    if not app_file.exists():
        print(f"❌ No se encuentra el archivo: {app_file}")
        return False
    
    return True

def main():
    """Función principal que inicia ambos servicios"""
    print("=" * 60)
    print("🤖 INICIANDO SISTEMA DE CLASIFICACIÓN DE CORREOS")
    print("=" * 60)
    
    # Verificar archivos necesarios
    if not check_requirements():
        print("\n❌ Archivos necesarios no encontrados. Asegúrate de estar en la carpeta interface/")
        sys.exit(1)
    
    # Verificar que el modelo exista
    root_dir = Path(__file__).resolve().parents[1]
    model_dir = root_dir / "models" / "clasfcorreos"
    
    if not model_dir.exists():
        print(f"\n⚠️  ADVERTENCIA: No se encuentra el modelo en {model_dir}")
        print("   Asegúrate de haber ejecutado el notebook de entrenamiento primero")
        print("   El sistema se iniciará, pero la API fallará al intentar cargar el modelo")
        input("\nPresiona Enter para continuar de todos modos...")
    
    print("\n📋 INSTRUCCIONES:")
    print("   - FastAPI se iniciará en: http://127.0.0.1:8000")
    print("   - Streamlit se iniciará en: http://localhost:8501")
    print("   - Presiona Ctrl+C en ambas terminales para detener todo")
    print("\n⏳ Esperando a que los servicios inicien...")
    
    # Iniciar FastAPI en un hilo separado
    api_thread = threading.Thread(target=run_fastapi)
    api_thread.daemon = True
    api_thread.start()
    
    # Iniciar Streamlit en el hilo principal
    try:
        run_streamlit()
    except KeyboardInterrupt:
        print("\n👋 Deteniendo todos los servicios...")
        sys.exit(0)

if __name__ == "__main__":
    main()