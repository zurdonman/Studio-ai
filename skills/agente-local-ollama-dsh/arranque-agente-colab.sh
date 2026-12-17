#!/usr/bin/env bash
# Arranque del agente local en Colab, sin compilar. mimo-v2.6:9b devuelve
# tool_calls nativos; Qwen2.5-Coder solo chatea. Uso: bash arranque-agente-colab.sh [num_ctx]
set -u
CTX="${1:-131072}"
BASE="mimo-v2.6:9b"
MODEL="agente"
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh >/tmp/ollama-install.log 2>&1 || { echo '{"error":"instalacion ollama"}'; exit 1; }
fi
if ! curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 nohup ollama serve >/tmp/ollama-serve.log 2>&1 &
  for _ in $(seq 1 30); do curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break; sleep 2; done
fi
ollama list 2>/dev/null | grep -q "^mimo-v2.6" || ollama pull "$BASE" || exit 1
printf 'FROM %s\nPARAMETER num_ctx %s\n' "$BASE" "$CTX" >/tmp/Modelfile-agente
ollama create "$MODEL" -f /tmp/Modelfile-agente || exit 1
python3 - "$MODEL" <<'PY'
import json, sys, urllib.request
body=json.dumps({"model":sys.argv[1],"max_tokens":256,"messages":[{"role":"user","content":"Lista los archivos de /content usando la terminal."}],"tools":[{"type":"function","function":{"name":"bash","description":"Ejecuta un comando bash","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]}).encode()
req=urllib.request.Request("http://127.0.0.1:11434/v1/chat/completions",data=body,headers={"Content-Type":"application/json"})
d=json.load(urllib.request.urlopen(req,timeout=600))
c=d["choices"][0]; calls=c["message"].get("tool_calls") or []
print(json.dumps({"ok":bool(calls),"finish_reason":c.get("finish_reason"),"tool_calls":[x["function"]["name"]+": "+x["function"]["arguments"] for x in calls]}))
PY
