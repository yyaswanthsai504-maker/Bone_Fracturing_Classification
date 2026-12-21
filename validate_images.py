from PIL import Image
from torchvision.datasets import ImageFolder
from data.data_loader import ROOT
if __name__=="__main__":
    bad=[]
    for path,_ in ImageFolder(ROOT/"dataset").samples:
        try:
            with Image.open(path) as im: im.convert("RGB").load()
        except Exception as e: bad.append(path); print(path,e)
    print("Invalid images:",len(bad))
    if bad: raise SystemExit(1)
