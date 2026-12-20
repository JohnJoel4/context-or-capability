# Runs every GPU model in the paper through a local Ollama server (Windows PowerShell).
# Usage, from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\run_gpu.ps1
# Resumable: re-running skips calls that are already in results\raw\.
$ErrorActionPreference = "Stop"
$OLLAMA = if ($env:OLLAMA) { $env:OLLAMA } else { "http://127.0.0.1:11434" }   # 127.0.0.1 is much faster than localhost on Windows
if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
$models = [ordered]@{
  "qwen3-1.7b" = "qwen3:1.7b"; "qwen3-4b" = "qwen3:4b"; "qwen3-8b" = "qwen3:8b";
  "qwen3.5-4b" = "qwen3.5:4b"; "qwen3.5-9b" = "qwen3.5:9b";
  "gemma4-e2b" = "gemma4:e2b"; "granite4.2-3b" = "granite4.2:3b"
}
$have = (ollama list) -join "`n"
foreach ($tag in $models.Values) { if ($have -notmatch [regex]::Escape($tag)) { ollama pull $tag } }
$assumeConds = "clean_plain,missing,stale_plain,wrong_retrieval,unanswerable"
foreach ($name in $models.Keys) {
  & $py src\run.py --name $name --backend ollama --model $models[$name] --base-url $OLLAMA --mode standard
}
# noise floor: identical second run of qwen3:8b
& $py src\run.py --name qwen3-8b-repeat --backend ollama --model qwen3:8b --base-url $OLLAMA --mode standard
foreach ($name in $models.Keys) {
  & $py src\run.py --name $name --backend ollama --model $models[$name] --base-url $OLLAMA --mode assume --conditions $assumeConds
}
ollama list | Out-File -Encoding utf8 results\ollama_models.txt
ollama --version | Out-File -Encoding utf8 -Append results\ollama_models.txt
Write-Host "All GPU runs finished."
