Set-Location -LiteralPath $PSScriptRoot
python -B tools/serve_demo.py --weights weights/continuous-smooth/model_seed_123.pkl --data data --device auto --port 8765 --open
