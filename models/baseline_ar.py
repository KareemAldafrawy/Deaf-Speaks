
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
%matplotlib inline
import pandas as pd

import os
import kagglehub
os.environ["KAGGLE_API_TOKEN"]="###"


path = kagglehub.dataset_download("salmaselmoghazy/aslad-190k-arabic-sign-language-alphabet-dataset")

print("Path to dataset files:", path)

for root,dirs,files in os.walk(path):
  print(root,len(dirs),len(files))
  if len(dirs)>5:
    print(dirs[:10])
    break

transform=transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
]) 

class baseline_ar(nn.Module):
  def __init__(self,out=32):
    super().__init__()
    self.features=nn.Sequential(
        nn.Conv2d(3,32,kernel_size=3,padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(2),

        nn.Conv2d(32,64,kernel_size=3,padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(2),

        nn.Conv2d(64,128,kernel_size=3,padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(2),

        nn.Conv2d(128,256,kernel_size=3,padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(2),

        nn.Conv2d(256,512,kernel_size=3,padding=1),
        nn.BatchNorm2d(512),
        nn.ReLU(inplace=False),
        nn.MaxPool2d(2),

        nn.AdaptiveAvgPool2d((1,1))

    )
    sef.classifier=nn.Sequential(
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(512,256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256,out)
    )
def forward(self,x):
      x=self.features(x)
      x=self.classifier(x)
      return x


