from collections import Counter
from torchvision.datasets import ImageFolder
from data.data_loader import ROOT
import csv
if __name__=="__main__":
    ds=ImageFolder(ROOT/"dataset"); counts=Counter(ds.targets)
    with (ROOT/"outputs"/"dataset_distribution.csv").open("w",newline="") as f:
        writer=csv.writer(f); writer.writerow(["class","count"]); writer.writerows((c,counts[i]) for i,c in enumerate(ds.classes))
    print(dict(zip(ds.classes,[counts[i] for i in range(len(ds.classes))])))
