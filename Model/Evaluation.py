import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchsummary import summary
from thop import profile
# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

training_data = datasets.CIFAR10(
    root="data",
    train=True,
    download=True,
    transform=ToTensor(),
)

# Download test data from open datasets.
test_data = datasets.CIFAR10(
    root="data",
    train=False,
    download=True,
    transform=ToTensor(),
)
batch_size = 256


train_dataloader = DataLoader(training_data, batch_size=batch_size,num_workers=1)
test_dataloader = DataLoader(test_data, batch_size=batch_size,num_workers=1)


device = "cuda" if torch.cuda.is_available() else "cpu"

def get_loader():
    return train_dataloader

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        # print(pred.shape,y.shape)
        loss = loss_fn(pred, y)
        # print(loss.item())

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
    return 100*correct,test_loss

def GetScore(model,epochs=1):
    acc_best = 0
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # input = torch.randn(64, 32, 32).to(device=device)
    # flops, params = profile(model,inputs=(input,))
    for t in range(epochs): 
        # print(f"Epoch {t+1}\n-------------------------------")
        train(train_dataloader, model, loss_fn, optimizer)
        # 每隔10轮调整学习率为原来的0.1倍
        if t % 50 == 0:
            for p in optimizer.param_groups:
                p['lr'] *= 0.7
        
        acc,loss = test(test_dataloader, model, loss_fn)
        if(acc>acc_best):
            acc_best = acc
        
    print(f"Test Error: \n Accuracy: {(acc):>0.1f}%, Avg loss: {loss:>8f} Best_Acc: {(acc_best):>0.1f}\n")
    return acc,acc_best

if __name__ == '__main__':
    pass