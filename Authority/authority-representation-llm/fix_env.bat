@echo off
echo Removing CPU versions of PyTorch...
pip uninstall -y torch torchvision torchaudio

echo.
echo Installing PyTorch with CUDA 12.1 support...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo Installing remaining research dependencies...
pip install transformers>=4.38.0 accelerate>=0.27.0 scikit-learn>=1.4.0 matplotlib>=3.8.0 umap-learn>=0.5.5 tqdm>=4.66.0 numpy>=1.26.0 pandas>=2.2.0 openai>=1.12.0

echo.
echo Environment fixed! You can now run the Python scripts.
pause
