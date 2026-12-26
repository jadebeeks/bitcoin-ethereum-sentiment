# The daily forecast only. Results are written to /app/forecast/data:
#   docker build -t btc-eth-forecast .
#   docker run --rm -v "$PWD/forecast/data:/app/forecast/data" btc-eth-forecast
FROM python:3.13-slim
WORKDIR /app
COPY forecast/requirements.txt forecast/requirements.txt
RUN pip install --no-cache-dir -r forecast/requirements.txt
COPY forecast forecast
ENTRYPOINT ["python", "-m", "forecast"]
CMD ["run"]
