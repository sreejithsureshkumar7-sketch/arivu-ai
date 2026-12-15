# Arivu AI - Free GPU Training

## Option 1: Google Colab (free)
1. colab.research.google.com open pannu, Google account login
2. New Notebook > Runtime > Change runtime type > T4 GPU
3. Files upload: train_gpu.py, bpe.py, corpus file
4. Cell la run: !python train_gpu.py corpus_10lakh.txt
5. Mudinja arivu_gpu_model.pt download pannu
Limit: free session sila mani neram dhaan, disconnect aagalam. Daily limit iruku.

## Option 2: Kaggle (free, best)
1. kaggle.com > Create > Notebook
2. Settings > Accelerator > GPU T4 x2 illa P100
3. Files upload panni run pannu
Limit: week ku 30 mani neram free GPU. Colab vida stable.

## Option 3: Lightning AI (free credits)
lightning.ai - monthly free GPU credits, studio la run pannalam.

## Option 4: Rent GPU (selavu)
RunPod / Vast.ai - T4/A100 hour ku $0.2-$1.5. Periya training ku mattum.
Selavu panna munnadi Sreejith approval venum.

## CPU alternative
Ippo namma CPU la dhaan train pandrom - 80,000 sample ku ~17 nimisham.
GPU la adhe velai 1 nimishathukulla mudiyum, full 10 lakh-um train pannalam.
