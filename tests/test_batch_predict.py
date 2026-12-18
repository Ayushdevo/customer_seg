import numpy as np
import pytest

from customer_seg.predict import predict_customer_clusters


def test_predicts_all_rows_once_in_input_order():
    class Scaler:
        feature_names_in_ = ["Frequency", "Monetary", "Recency"]
        calls = 0

        def transform(self, data):
            self.calls += 1
            assert list(data.columns) == self.feature_names_in_
            assert data.to_numpy().tolist() == [[2, 3, 1], [5, 6, 4]]
            return data.to_numpy()

    class Model:
        calls = 0

        def predict(self, data):
            self.calls += 1
            assert data.shape == (2, 3)
            return np.array([2, 1])

    model, scaler = Model(), Scaler()
    assert predict_customer_clusters(model, scaler, [(1, 2, 3), (4, 5, 6)]) == [2, 1]
    assert model.calls == scaler.calls == 1


def test_invalid_row_stops_before_using_estimators():
    with pytest.raises(ValueError, match="Row 2: Frequency"):
        predict_customer_clusters(None, None, [(1, 2, 3), (1, float("nan"), 3)])
    assert predict_customer_clusters(None, None, []) == []


def test_log_transform_validates_raw_input_before_scaling():
    import math

    class Scaler:
        def transform(self, features):
            assert features.tolist() == [[0, math.log(2), math.log(4)]]
            return features

    class Model:
        def predict(self, features):
            return [2]

    assert predict_customer_clusters(Model(), Scaler(), [(0, 1, 3)], transform="log1p") == [2]
    with pytest.raises(ValueError, match="Monetary must be at least"):
        predict_customer_clusters(None, None, [(0, 1, -1)], transform="log1p")


def test_mixed_boolean_labels_are_not_coerced_to_cluster_ids():
    class Scaler:
        def transform(self, features):
            return features

    class Model:
        def predict(self, features):
            return [0, True]

    with pytest.raises(ValueError, match="finite integer"):
        predict_customer_clusters(Model(), Scaler(), [(1, 2, 3), (4, 5, 6)])
