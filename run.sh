#!/bin/bash

export BENCHMARK_MODEL=<MODEL_NAME>
export BENCHMARK_BASE_URL=http://.../v1
export BENCHMARK_THREADS=128
export OPENAI_API_KEY=...

MODEL_PRETTY=$(echo $BENCHMARK_MODEL | tr '/' '-')

python -m simple-evals.simple_evals \
    --model $MODEL_PRETTY \
    --eval drop,simpleqa \
    --n-threads $BENCHMARK_THREADS
