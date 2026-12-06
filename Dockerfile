# Verse 2.0 with the CROWN sensor-program backend (auto_LiRPA), CPU only.
#   docker build -t verse .
#   docker run --rm -it verse                       # a shell in /workspace/Verse-library
#   docker run --rm verse python tests/run_demos.py --suite crown
# Debian trixie: its glibc (2.41) is new enough for the z3-solver wheels on both amd64 and arm64.
FROM python:3.12-slim-trixie

ENV PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

# git: pip installs auto_LiRPA from GitHub
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch, in the range auto_LiRPA 0.8 supports
RUN pip install "torch<2.12" --index-url https://download.pytorch.org/whl/cpu

WORKDIR /workspace/Verse-library
# Dependencies first, so editing demos does not reinstall them
COPY pyproject.toml README.md Licence.txt ./
COPY verse ./verse
RUN pip install ".[crown]" \
    && pip install "auto_LiRPA @ git+https://github.com/Verified-Intelligence/auto_LiRPA.git@e393035" --ignore-requires-python

COPY . .
CMD ["bash"]
