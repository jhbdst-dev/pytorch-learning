import torch

from models.model import SimpleModel
from evaluation.predict import predict


def test_predict_returns_expected_value():
    model = SimpleModel()

    with torch.no_grad():
        model.linear.weight.fill_(2.0)
        model.linear.bias.fill_(0.0)

    x = torch.tensor([[6.0]])

    actual_pred = predict(model, x)
    expected_pred = torch.tensor([[12.0]])

    assert torch.equal(actual_pred, expected_pred)
    assert actual_pred.shape == (1, 1)
    assert actual_pred.requires_grad is False


def test_predict_handles_multiple_inputs():
    model = SimpleModel()

    with torch.no_grad():
        model.linear.weight.fill_(2.0)
        model.linear.bias.fill_(0.0)

    x = torch.tensor(
        [[6.0], [7.0], [8.0]],
        dtype=torch.float32
    )

    actual_pred = predict(model, x)
    expected_pred = torch.tensor([[12.0], [14.0], [16.0]])

    assert torch.equal(actual_pred, expected_pred)
    assert actual_pred.shape == (3, 1)
    assert actual_pred.requires_grad is False


def test_predict_multi_feature():

    # 1. 모델 생성
    model = SimpleModel(in_features=3)

    # 2. weight / bias 직접 설정
    with torch.no_grad():
        model.linear.weight.copy_(
            torch.tensor([[2.0, 3.0, 4.0]])
        )
        model.linear.bias.fill_(1.0)

    # 3. 입력 데이터 생성
    x = torch.tensor(
        [[1,2,3], [2,1,4], [3,4,1]],
        dtype=torch.float32
    )

    # 4. predict() 실행
    actual_pred = predict(model, x)

    # 5. 예상 예측값 생성
    expected_pred = torch.tensor([[21.0], [24.0], [23.0]])

    # 6. 실제 예측값과 예상 예측값 비교
    assert torch.equal(actual_pred, expected_pred)

    # 7. Shape 검증
    assert actual_pred.shape == (3, 1)

    # 8. dtype 검증
    assert actual_pred.dtype == torch.float32

    # 9. requires_grad 검증
    assert actual_pred.requires_grad is False