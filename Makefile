PY ?= python3
export PYTHONPATH := src
.PHONY: data run sample test
data:
	curl -fL -o data/raw/secom.zip https://archive.ics.uci.edu/static/public/179/secom.zip
	unzip -o data/raw/secom.zip -d data/raw
run:
	$(PY) -m pipeline
sample:
	$(PY) -m pipeline --sample
test:
	$(PY) -m pytest -q
