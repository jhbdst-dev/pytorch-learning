import torch

from data.dataset import MyDataset
from data.dataloader import create_dataloader
from models.model import SimpleModel
from losses.loss import create_loss_function
from optimizers.optimizer import create_optimizer
from training.train import train_one_epoch


def test_train_loss_decreases():
    torch.manual_seed(42)

    x = torch.tensor(
        [[1], [2], [3], [4], [5]],
        dtype=torch.float32
    )
    y = 2 * x

    # TODO 1: Dataset 생성
    dataset = MyDataset(x, y)

    # TODO 2: DataLoader 생성
    dataloader = create_dataloader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    # TODO 3: Model 생성
    model = SimpleModel()

    # TODO 4: Loss Function 생성
    criterion = create_loss_function()
    
    # TODO 5: Optimizer 생성
    optimizer = create_optimizer(model)

    # TODO 6: 학습 전 Loss 측정
    model.eval()

    with torch.no_grad():
        initial_pred = model(x)
        initial_loss = criterion(initial_pred, y).item()

    print("초기 예측값 :", initial_pred)
    print("초기 Loss :", initial_loss)

    # TODO 7: 반복 학습
    for epoch in range(10):
        avg_loss = train_one_epoch(model, dataloader, criterion, optimizer)

        print(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}")

    # TODO 8: 학습 후 Loss 측정
    model.eval()

    with torch.no_grad():
        final_pred = model(x)
        final_loss = criterion(final_pred, y).item()

    print("최종 예측값 :", final_pred)
    print("최종 Loss :", final_loss)

    assert final_loss < initial_loss


def test_train_multi_feature_loss_decreases():
    torch.manual_seed(42)

    # 1. 입력 데이터 x 생성
    x = torch.tensor([
        [1.0, 2.0, 3.0],
        [2.0, 1.0, 4.0],
        [3.0, 4.0, 1.0],
        [4.0, 3.0, 2.0],
        [5.0, 1.0, 3.0]
    ], dtype=torch.float32)

    # 2. 정답 데이터 y 생성
    x1 = x[:, 0:1]
    x2 = x[:, 1:2]
    x3 = x[:, 2:3]

    y = 2 * x1 + 3 * x2 + 4 * x3 + 1

    # 3. Dataset / DataLoader 생성
    dataset = MyDataset(x, y)

    dataloader = create_dataloader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    # 4. Model / Loss / Optimizer 생성
    model = SimpleModel(in_features=3)

    criterion = create_loss_function()
    
    optimizer = create_optimizer(model)

    # 5. 학습 전 Loss 측정
    model.eval()

    with torch.no_grad():
        initial_pred = model(x)
        initial_loss = criterion(initial_pred, y).item()

    print("초기 예측값 :", initial_pred)
    print("초기 Loss :", initial_loss)

    # 6. 10 Epoch 반복 학습
    for epoch in range(10):
        avg_loss = train_one_epoch(model, dataloader, criterion, optimizer)

        print(f"Epoch {epoch + 1}: Loss = {avg_loss:.4f}")

    # 7. 학습 후 Loss 측정
    model.eval()

    with torch.no_grad():
        final_pred = model(x)
        final_loss = criterion(final_pred, y).item()

    print("최종 예측값 :", final_pred)
    print("최종 Loss :", final_loss)

    # 8. 손실 감소 여부 검증
    assert final_loss < initial_loss