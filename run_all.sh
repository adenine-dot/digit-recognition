#!/usr/bin/env bash
# Full pipeline on MNIST. Roughly 30-60 min on a laptop CPU (the experiment grid dominates).
set -e
python -m src.gradcheck                                   # 1. prove backprop is correct
python -m pytest -q                                       # 2. unit tests
python -m src.experiments --epochs 15                     # 3. lr x activation grid + hidden-unit study
BEST_ACT=$(python -c "import json;print(json.load(open('results/experiments/best_config.json'))['best_activation'])")
BEST_LR=$(python -c "import json;print(json.load(open('results/experiments/best_config.json'))['best_lr'])")
python -m src.train_scratch --activation $BEST_ACT --lr $BEST_LR --hidden 128 --epochs 30   # 4. final scratch model
python -m src.torch_models --activation $BEST_ACT --lr $BEST_LR --hidden 128 --epochs 30    # 5. PyTorch MLP + CNN
python -m src.compare                                     # 6. comparison table
python -m src.visualize                                   # 7. weights + misclassified (bonus)
python -m src.robustness                                   # 8. accuracy on shifted digits
echo "Done. Launch the demo with: python app/demo_gradio.py"
