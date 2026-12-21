from torchvision.datasets import ImageFolder
from data.data_loader import ROOT
if __name__=="__main__":
    ds=ImageFolder(ROOT/"dataset"); print(ds.classes,len(ds))
