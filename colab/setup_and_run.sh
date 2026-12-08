#!/bin/bash
# Runs ON the Colab VM. Serves an open model with vLLM (OpenAI-compatible API on
# :8000) and runs every benchmark arm against it, in parallel, resumable.
#   MODEL  = HuggingFace repo of the model to serve
#   NAME   = name the benchmark reports for it
set -u
MODEL=${MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}
NAME=${NAME:-qwen2.5-14b-instruct-awq}
MAXLEN=${MAXLEN:-32768}
W=/content/cc; cd $W
mkdir -p logs
if ! python -c "import vllm" 2>/dev/null; then
  pip -q install vllm > logs/pip.log 2>&1 || { echo "pip failed"; exit 1; }
fi
if [ ! -f /content/model/config.json ]; then
  python -c "from huggingface_hub import snapshot_download as s; s('$MODEL', local_dir='/content/model')" > logs/download.log 2>&1 || { echo "download failed"; exit 1; }
fi
if ! curl -s localhost:8000/v1/models | grep -q "$NAME"; then
  nohup python -m vllm.entrypoints.openai.api_server --model /content/model \
    --served-model-name "$NAME" --max-model-len $MAXLEN --gpu-memory-utilization 0.90 \
    --port 8000 > logs/vllm.log 2>&1 &
  for i in $(seq 1 120); do curl -s localhost:8000/v1/models | grep -q "$NAME" && break; sleep 10; done
fi
curl -s localhost:8000/v1/models | grep -q "$NAME" || { echo "vllm not up"; tail -20 logs/vllm.log; exit 1; }
export LOCAL_KEY=local-vllm
for ds in easy hard; do
  f=evaluation_data/pr_diff_100.jsonl; [ $ds = hard ] && f=evaluation_data/pr_diff_hard_60.jsonl
  for arm in single-llm single-llm-anchored single-llm-scanner single-llm-rag single-llm-vote5 multi-llm-no-critic full-agentic; do
    if ! pgrep -f "out output/real_llm/${NAME}/${ds} --arms $arm\$" >/dev/null; then
      nohup python scripts/run_real_llm_benchmark.py $f --model "$NAME" \
        --base-url http://127.0.0.1:8000/v1 --api-key-env LOCAL_KEY \
        --time-budget 1800 --request-timeout 600 \
        --out output/real_llm/${NAME}/${ds} --arms $arm > logs/${ds}_${arm}.log 2>&1 &
    fi
  done
done
echo started
