FROM gatedfix-verifier:1
USER root
RUN python -m pip install --no-cache-dir sympy==1.14.0 PyYAML==6.0.3
USER 65534:65534
