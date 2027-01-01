#!/usr/bin/env bash
# Deploy the staged model from the local cache path with the vLLM version
# configured in .env. Recreates the model row (delete + create) so
# backend_version always follows the current VLLM_VERSION, and enables the
# model route so the OpenAI endpoints resolve the model name.
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source .env

UI="http://localhost:${UI_PORT}"
JAR=/tmp/agp-deploy.jar
MEM_UTIL="${GPU_MEM_UTIL:-0.25}"
MODEL_DIR_NAME="${MODEL_REPO##*/}"

curl -s -c "$JAR" -X POST "${UI}/auth/login" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  --data-urlencode "username=admin" \
  --data-urlencode "password=${BOOTSTRAP_PASSWORD}" \
  -o /dev/null

cluster_id=$(curl -s -b "$JAR" "${UI}/v2/clusters" |
  python3 -c "import json,sys; d=json.load(sys.stdin); items=d if isinstance(d,list) else d.get('items',[]); print(items[0]['id'])")

# a same-named model from a previous round is deleted instead of updated:
# v2.1.1 PUT requires the full body and stale ready-state races make
# delete+recreate the deterministic path
old_id=$(curl -s -b "$JAR" "${UI}/v2/models" |
  python3 -c "import json,sys; d=json.load(sys.stdin); items=d if isinstance(d,list) else d.get('items',[]); m=[x for x in items if x['name']=='${MODEL_NAME}']; print(m[0]['id'] if m else '')")
if [ -n "$old_id" ]; then
  curl -s -b "$JAR" -X DELETE "${UI}/v2/models/${old_id}" -o /dev/null
  echo "removed old model id=${old_id}"
fi

curl -s -b "$JAR" -X POST "${UI}/v2/models" -H "Content-Type: application/json" -d "{
  \"name\": \"${MODEL_NAME}\",
  \"source\": \"local_path\",
  \"local_path\": \"/var/lib/gpustack/cache/${MODEL_DIR_NAME}\",
  \"backend\": \"vLLM\",
  \"backend_version\": \"${VLLM_VERSION}\",
  \"cluster_id\": ${cluster_id},
  \"enable_model_route\": true,
  \"backend_parameters\": [\"--gpu-memory-utilization=${MEM_UTIL}\"]
}" | python3 -c "import json,sys; d=json.load(sys.stdin); print('created model id:', d.get('id'), d.get('name'), 'vLLM', d.get('backend_version'))"

echo "waiting for instance (first round pulls the ${VLLM_VERSION} runner via the mirror)..."
for _ in $(seq 1 80); do
  st=$(curl -s -b "$JAR" "${UI}/v2/model-instances" |
    python3 -c "import json,sys; d=json.load(sys.stdin); items=d if isinstance(d,list) else d.get('items',[]); m=[x for x in items if x['name'].startswith('${MODEL_NAME}')]; print(m[0]['state'] if m else 'none')")
  case "$st" in
    running) echo "instance: running"; exit 0 ;;
    *error*) echo "instance: $st";
             curl -s -b "$JAR" "${UI}/v2/model-instances" | python3 -c "import json,sys; d=json.load(sys.stdin); items=d if isinstance(d,list) else d.get('items',[]); [print(x.get('state_message','')[:300]) for x in items if x['name'].startswith('${MODEL_NAME}')]"; exit 1 ;;
  esac
  sleep 15
done
echo "timeout waiting for instance"; exit 1
