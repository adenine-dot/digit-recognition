@echo off
rem full pipeline on MNIST for windows (same steps as run_all.sh). run it from the project folder.
python -m src.gradcheck || exit /b 1
python -m pytest -q || exit /b 1
python -m src.experiments --epochs 15 || exit /b 1
python -c "import json;c=json.load(open('results/experiments/best_config.json'));print(c['best_activation'],c['best_lr'])" > best.txt
for /f "tokens=1,2" %%a in (best.txt) do (set BEST_ACT=%%a& set BEST_LR=%%b)
del best.txt
python -m src.train_scratch --activation %BEST_ACT% --lr %BEST_LR% --hidden 128 --epochs 30 || exit /b 1
python -m src.torch_models --activation %BEST_ACT% --lr %BEST_LR% --hidden 128 --epochs 30 || exit /b 1
python -m src.compare || exit /b 1
python -m src.visualize || exit /b 1
python -m src.robustness || exit /b 1
echo Done. Launch the demo with: python app/demo_gradio.py
