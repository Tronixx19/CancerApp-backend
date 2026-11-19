import time
import requests
import statistics

# URL de tu endpoint local o desplegado
URL = "http://localhost:8000/predict"
# Ruta a una imagen de prueba real de tu dataset
IMAGE_PATH = "test_image.jpg"

LATENCIES = []
NUM_REQUESTS = 30  # 30 peticiones son suficientes para significancia estadística

print(f"Iniciando pruebas de latencia sobre {URL} ({NUM_REQUESTS} peticiones)...")

with open(IMAGE_PATH, "rb") as img_file:
    img_bytes = img_file.read()

for i in range(NUM_REQUESTS):
    files = {"file": ("image.jpg", img_bytes, "image/jpeg")}
    
    t_start = time.perf_counter()
    response = requests.post(URL, files=files)
    t_end = time.perf_counter()
    
    if response.status_code == 200:
        elapsed = t_end - t_start
        LATENCIES.append(elapsed)
        print(f"Petición {i+1:02d}: {elapsed:.3f} s (Status: {response.status_code})")
    else:
        print(f"Petición {i+1:02d}: Falló con código {response.status_code}")
    
    time.sleep(0.1)  # Pequeña pausa entre requests

mean_lat = statistics.mean(LATENCIES)
std_lat = statistics.stdev(LATENCIES)
min_lat = min(LATENCIES)
max_lat = max(LATENCIES)

print("\n--- RESULTADOS ESTADÍSTICOS ---")
print(f"Peticiones exitosas: {len(LATENCIES)}/{NUM_REQUESTS}")
print(f"Latencia promedio:   {mean_lat:.2f} s")
print(f"Desviación estándar: ±{std_lat:.2f} s")
print(f"Mínimo:              {min_lat:.2f} s")
print(f"Máximo:              {max_lat:.2f} s")