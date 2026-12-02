import torch
from torch import nn

torch.manual_seed(0)  # makes runs repeatable

def make_data(n, w):
    x = torch.randn(n, 15)
    y = x @ w + 0.01 * torch.randn(n, 15)
    return x, y

def main():
    w = torch.randn(15, 15)                 # the true relationship, defined once
    x_train, y_train = make_data(42, w)
    x_test, y_test = make_data(100, w)      # fresh data the model never trains on

    model = nn.Linear(15, 15)
    loss_fn = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr= .01)

    for step in range(1000):
        loss = loss_fn(model(x_train), y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 25 == 0:
            print(f"step {step + 1}: train loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        test_loss = loss_fn(model(x_test), y_test).item()
    print(f"test loss: {test_loss:.4f}")

    torch.save(model.state_dict(), "model.pt")

if __name__ == "__main__":
    main()