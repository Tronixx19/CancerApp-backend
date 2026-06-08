# Usamos una versión ligera de Python
FROM python:3.10-slim

# Creamos la carpeta de trabajo
WORKDIR /app

# Copiamos la lista de librerías y las instalamos
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos el resto de los archivos (tu modelo y main.py)
COPY . .

# Hugging Face exige que la aplicación corra en el puerto 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]