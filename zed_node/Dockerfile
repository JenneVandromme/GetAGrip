# Tag must match the board's L4T (JetPack 7.2 = r39.2); check with `wendy device info`.
FROM stereolabs/zed:5.6-py-runtime-l4t-r39.2

WORKDIR /app
COPY app.py .
ENV PYTHONUNBUFFERED=1
CMD ["python3", "app.py"]
