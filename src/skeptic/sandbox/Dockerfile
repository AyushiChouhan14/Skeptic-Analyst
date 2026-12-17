FROM python:3.11-slim

# Analysis libraries only. No network clients beyond what these packages pull in.
RUN pip install --no-cache-dir pandas numpy scipy matplotlib plotly

WORKDIR /work
