from lib.model import SimpleNN
from lib.preprocess import KWheatDataSet2
import torch

checkpoint = torch.load('./model/model_0.pt', map_location='cpu', weights_only=False)

model = checkpoint['model']
model.eval()

dataSet = KWheatDataSet2('./input/test.vcf')

pred = model(dataSet[0])
print(pred.item())