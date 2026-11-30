import torch

from data.dataset import MyDataset
from data.dataloader import create_dataloader
from models.model import SimpleModel
from losses.loss import create_loss_function
from optimizers.optimizer import create_optimizer
from training.train import train_one_epoch
from evaluation.evaluate import evaluate
from main import main


def test_training_loss_decreases():
    # 동일한 데이터로 학습을 반복하면 손실이 감소하는지 검증한다.
    torch.manual_seed(42)

    x = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0], [5.0]],
        dtype=torch.float32
    )
    y = 2 * x

    dataset = MyDataset(x, y)

    dataloader = create_dataloader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    model = SimpleModel()
    criterion = create_loss_function()
    optimizer = create_optimizer(model)

    first_loss = train_one_epoch(
        model,
        dataloader,
        criterion,
        optimizer
    )

    for epoch in range(199):
        last_loss = train_one_epoch(model, dataloader, criterion, optimizer)

    assert first_loss > last_loss


def test_evaluation_after_training():
    # 학습에 사용하지 않은 입력 6~8에 대한 평가 손실을 검증한다.
    torch.manual_seed(42)

    # 학습 데이터: x=1~5, y=2x
    x = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0], [5.0]],
        dtype=torch.float32
    )
    y = 2 * x

    train_dataset = MyDataset(x, y)
    train_loader = create_dataloader(
        train_dataset,
        batch_size=2,
        shuffle=False
    )

    model = SimpleModel()
    criterion = create_loss_function()
    optimizer = create_optimizer(model)

    # 학습 단계에서만 Optimizer 사용
    for epoch in range(200):
        train_one_epoch(model, train_loader, criterion, optimizer)
        
    # 평가 데이터: 학습에 사용하지 않은 x=6~8
    eval_x = torch.tensor(
        [[6.0], [7.0], [8.0]],
        dtype=torch.float32
    )
    eval_y = 2 * eval_x

    eval_dataset = MyDataset(eval_x, eval_y)
    eval_loader = create_dataloader(
        eval_dataset,
        batch_size=2,
        shuffle=False
    )

    # evaluate()는 파라미터를 수정하지 않으므로 Optimizer가 필요 없음
    eval_loss = torch.as_tensor(evaluate(model, eval_loader, criterion))

    assert eval_loss.ndim == 0
    assert torch.isfinite(eval_loss).item()
    assert 0 <= eval_loss.item() < 0.1


def test_main_integration():
    # 학습 → 평가 → 다중 출력 예측 검증
    result = main()

    train_loss = torch.as_tensor(
        result["train_loss"]
    )

    eval_loss = torch.as_tensor(
        result["eval_loss"]
    )

    prediction = result["prediction"]

    # 손실값 검증
    assert train_loss.ndim == 0
    assert eval_loss.ndim == 0

    assert torch.isfinite(train_loss).item()
    assert torch.isfinite(eval_loss).item()

    assert train_loss.item() >= 0
    assert 0 <= eval_loss.item() < 0.1

    # 예측 결과 검증
    assert prediction.shape == (1, 2)
    assert prediction.dtype == torch.float32
    assert torch.isfinite(prediction).all().item()

    # 다중 출력 정답
    expected = torch.tensor(
        [[30.0, 18.0]],
        dtype=torch.float32
    )

    assert torch.allclose(
        prediction,
        expected,
        atol=1.0,
        rtol=0.0
    )


def test_multi_output_training_loss_decreases():
    torch.manual_seed(42)

    x = torch.tensor([
        [1.0, 2.0, 3.0],
        [2.0, 1.0, 4.0],
        [3.0, 4.0, 1.0],
        [4.0, 3.0, 2.0],
        [5.0, 1.0, 3.0]
    ], dtype=torch.float32)

    x1 = x[:, 0:1]
    x2 = x[:, 1:2]
    x3 = x[:, 2:3]

    y1 = 2 * x1 + 3 * x2 + 4 * x3 + 1
    y2 = 3 * x1 + 2 * x2 + x3 + 2

    y = torch.cat((y1, y2), dim=1)

    dataset = MyDataset(x, y)

    dataloader = create_dataloader(
        dataset,
        batch_size=2,
        shuffle=False
    )

    model = SimpleModel(
        in_features=3,
        out_features=2
    )

    criterion = create_loss_function()
    optimizer = create_optimizer(model)

    first_loss = train_one_epoch(
        model,
        dataloader,
        criterion,
        optimizer
    )

    for epoch in range(199):
        last_loss = train_one_epoch(
            model,
            dataloader,
            criterion,
            optimizer
        )

    assert first_loss > last_loss
    assert last_loss < 0.01