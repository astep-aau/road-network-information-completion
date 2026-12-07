# The image that runs the API on the server. The deploy workflow (.github/workflows/deploy.yml) builds it on every
# push to main, and Kubernetes (k8s/deployment.yaml) runs it. Only the API goes in: .dockerignore leaves out the
# ML code, the tests and local files.

# The same Python version as CI and local development
FROM python:3.13

# The folder inside the image where the code goes. The commands below run from here, so the code ends up in
# /app/src and uvicorn can import it as src.api.main, just like when you run it from the repo root.
WORKDIR /app

# Install the packages before copying the code. Docker reuses this step from the last build as long as
# requirements.txt has not changed, so a code-only change builds in seconds instead of reinstalling everything.
# --no-cache-dir: pip does not keep its download cache, which would only make the image bigger.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the repo into /app, minus everything in .dockerignore. This comes after the install, because the code
# changes on almost every push and would otherwise make Docker reinstall the packages every time.
COPY . .

# Makes print and log lines show up in `kubectl logs` at once, instead of being held back in a buffer.
# The settings of the API itself (ENV, DEBUG, DATABASE_URL) are in k8s/deployment.yaml.
ENV PYTHONUNBUFFERED=1

# The API listens on port 8000. k8s/service.yaml sends traffic from port 80 to it.
EXPOSE 8000

# --host 0.0.0.0 accepts connections from outside the container. The default (127.0.0.1) would only accept
# connections from inside it, so nobody could reach the API.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
