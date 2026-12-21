import torch
from models import build
def test_model():
    m=build('efficientnet',3).eval()
    with torch.no_grad(): assert m(torch.zeros(1,3,224,224)).shape==(1,3)
if __name__=="__main__":
    test_model(); print("Passed")
