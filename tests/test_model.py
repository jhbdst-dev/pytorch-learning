import torch
from models.model import SimpleModel
from data.dataset import MyDataset
from data.dataloader import create_dataloader


def test_model_output_shape():
    model = SimpleModel()

    x = torch.tensor(
        [[1], [2], [3], [4], [5]],
        dtype=torch.float32
    )

    y_pred = model(x)

    assert y_pred.shape == (5, 1)


def test_model_parameters():
    model = SimpleModel()

    weight = model.linear.weight
    bias = model.linear.bias

    assert weight.shape == (1,1)
    assert bias.shape == (1,)


def test_model_dataloader():

    x = torch.tensor([[1], [2], [3], [4], [5]], dtype=torch.float32)
    y = 2 * x

    dataset = MyDataset(x, y)
    model = SimpleModel()

    dataloader = create_dataloader(
        dataset,
        batch_size=2
    )

    batch_count = 0

    for batch_x, batch_y in dataloader:
        y_pred = model(batch_x)

        assert y_pred.shape == batch_x.shape

        batch_count += 1

    assert batch_count == 3


def test_model_multi_feature_output_shape():

    # 1. 모델 생성
    model = SimpleModel(in_features=3)

    # 2. 입력 Tensor 생성
    x = torch.tensor(
        [[1, 2, 3], 
        [4, 5, 6],
        [7, 8, 9],
        [10, 11, 12]],
        dtype=torch.float32
    )

    # 3. 순전파 실행
    y_pred = model(x)

    # 4. 출력 Shape 검증
    assert y_pred.shape == (4, 1)


def test_model_multi_feature_parameters():

    model = SimpleModel(in_features=3)

    weight = model.linear.weight
    bias = model.linear.bias

    assert weight.shape == (1,3)
    assert bias.shape == (1,)


def test_model_multi_feature_dataloader():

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

    # 3. Dataset 생성
    dataset = MyDataset(x, y)

    # 4. 모델 생성
    model = SimpleModel(in_features=3)

    # 5. DataLoader 생성
    dataloader = create_dataloader(
        dataset,
        batch_size=2,
        shuffle=False,
        drop_last=False
    )

    batch_count = 0

    for batch_x, batch_y in dataloader:
        y_pred = model(batch_x)

        # 6. 입력 특성 수 검증
        assert batch_x.shape[1] == 3

        # 7. 예측값과 정답의 Shape 일치 검증
        assert y_pred.shape == batch_y.shape

        batch_count += 1

    # 8. 전체 Batch 개수 검증
    assert batch_count == 3