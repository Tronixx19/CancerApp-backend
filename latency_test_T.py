import time
import requests
import statistics

# URL de tu endpoint local o desplegado
URL = "http://localhost:8000/predict"
# Ruta a una imagen de prueba real de tu dataset
IMAGE_PATH = "test_image.jpg"

LATENCIES = []
DURACION_PRUEBA_SEGUNDOS = 60  # Define cuántos segundos quieres que dure la prueba

print(f"Iniciando prueba de latencia sobre {URL} durante {DURACION_PRUEBA_SEGUNDOS} segundos...")

# Leemos la imagen una sola vez en memoria para no penalizar el disco duro en la medición
with open(IMAGE_PATH, "rb") as img_file:
    img_bytes = img_file.read()

# Marcamos la hora de inicio general
tiempo_inicio_global = time.perf_counter()
contador_peticiones = 0

# El bucle se ejecutará mientras el tiempo transcurrido sea menor a la duración definida
while (time.perf_counter() - tiempo_inicio_global) < DURACION_PRUEBA_SEGUNDOS:
    files = {"file": ("image.jpg", img_bytes, "image/jpeg")}
    
    t_start = time.perf_counter()
    response = requests.post(URL, files=files)
    t_end = time.perf_counter()
    
    contador_peticiones += 1
    
    if response.status_code == 200:
        elapsed = t_end - t_start
        LATENCIES.append(elapsed)
        print(f"Petición {contador_peticiones:03d}: {elapsed:.3f} s (Status: {response.status_code})")
    else:
        print(f"Petición {contador_peticiones:03d}: Falló con código {response.status_code}")
    
    time.sleep(0.1)  # Pequeña pausa para no saturar al 100% tu CPU localmente

# Una vez que termina el tiempo, calculamos los resultados
if len(LATENCIES) > 0:
    mean_lat = statistics.mean(LATENCIES)
    # Solo calculamos la desviación estándar si hay más de 1 dato
    std_lat = statistics.stdev(LATENCIES) if len(LATENCIES) > 1 else 0
    min_lat = min(LATENCIES)
    max_lat = max(LATENCIES)

    print("\n--- RESULTADOS ESTADÍSTICOS ---")
    print(f"Tiempo de prueba:    {DURACION_PRUEBA_SEGUNDOS} segundos")
    print(f"Peticiones exitosas: {len(LATENCIES)}/{contador_peticiones}")
    print(f"Latencia promedio:   {mean_lat:.2f} s")
    print(f"Desviación estándar: ±{std_lat:.2f} s")
    print(f"Mínimo:              {min_lat:.2f} s")
    print(f"Máximo:              {max_lat:.2f} s")
else:
    print("\nNo se registraron peticiones exitosas para calcular estadísticas.")