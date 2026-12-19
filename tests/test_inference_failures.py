import unittest

from customer_seg.predict import predict_customer_cluster


class ValidScaler:
    def transform(self, data):
        return data


class ValidModel:
    def predict(self, data):
        return [0]


class FailedEstimator:
    def transform(self, data):
        raise RuntimeError("internal estimator failure")

    def predict(self, data):
        raise RuntimeError("internal estimator failure")


class InferenceFailureTests(unittest.TestCase):
    def test_scaler_exception_has_stable_boundary_error(self):
        with self.assertRaisesRegex(ValueError, "Scaler could not transform") as error:
            predict_customer_cluster(ValidModel(), FailedEstimator(), 1, 2, 3)
        self.assertIsInstance(error.exception.__cause__, RuntimeError)

    def test_model_exception_has_stable_boundary_error(self):
        with self.assertRaisesRegex(ValueError, "Model could not predict") as error:
            predict_customer_cluster(FailedEstimator(), ValidScaler(), 1, 2, 3)
        self.assertIsInstance(error.exception.__cause__, RuntimeError)

    def test_successful_estimators_still_predict(self):
        self.assertEqual(predict_customer_cluster(ValidModel(), ValidScaler(), 1, 2, 3), 0)
