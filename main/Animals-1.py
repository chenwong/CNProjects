import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.optim as optim
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import random

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

dataset = datasets.ImageFolder(root="C:/Users/11589/PycharmProjects/PythonProject1/datasets/Animals-10/raw-img", transform=transform)

train_ratio = 0.8
train_size = int(len(dataset) * train_ratio)
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"Classes: {dataset.classes}")
print(f"Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")

def show_random_sample(dataset, class_name, num_samples=5):
    indices = random.sample(range(len(dataset)), num_samples)
    plt.figure(figsize=(15, 3))

    for i, idx in enumerate(indices):
        image, label = dataset[idx]

        print(image.size())

        if isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).numpy()

        plt.subplot(1, num_samples, i+1)
        plt.imshow(image)
        plt.title(f"{class_name[label]} ({label})")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

class_name = dataset.classes
#show_random_sample(dataset=dataset, class_name=class_name, num_samples=5)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=2, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=2, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=2, padding=1)
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=2, padding=1)

        self.relu = nn.ReLU()
        self.maxPool = nn.MaxPool2d(kernel_size=2)
        self.dropout = nn.Dropout(p=0.3)
        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(in_features=256 * 14 * 14, out_features=512)
        self.fc2 = nn.Linear(in_features=512, out_features=10)


    def forward(self, x):
        x = self.maxPool(self.relu(self.conv1(x)))
        x = self.maxPool(self.relu(self.conv2(x)))
        x = self.maxPool(self.relu(self.conv3(x)))
        x = self.maxPool(self.relu(self.conv4(x)))
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = CNN()
#model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device=device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(params=model.parameters(), lr=1e-3)

def trainModel(model, dataloader, criterion, optimizer, epochs=10):
    model.train()
    for epoch in range(epochs):
        train_loss = 0
        for images, labels in dataloader:
            images, labels = images.to(device=device), labels.to(device=device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        print(f"Epoch: {epoch+1}/{epochs}, Loss: {train_loss/len(dataloader)}")

trainModel(model=model, dataloader=train_loader, criterion=criterion, optimizer=optimizer)

def testModel(model, dataloader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for image, label in dataloader:
            image, label = image.to(device=device), label.to(device=device)

            output = model(image)
            loss = criterion(output, label)
            test_loss += loss.item()
            _, predict = torch.max(output, 1)
            correct += (predict == label).sum().item()
            total += label.size(0)

    avg_loss = test_loss / len(dataloader)
    accuracy = 100 * correct / total

    print(f"Validation loss: {avg_loss:.4f}, Validation accuracy: {accuracy:.2f}%")

testModel(model=model, dataloader=test_loader, criterion=criterion)