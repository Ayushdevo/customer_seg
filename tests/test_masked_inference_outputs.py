import unittest
from types import SimpleNamespace
import numpy as np
from customer_seg.predict import predict_customer_clusters


class MaskedInferenceOutputsTest(unittest.TestCase):
    def test_hidden_scaler_or_model_value_cannot_be_used_as_prediction(self):
        rows=[(1,2,3)]
        scaler=SimpleNamespace(transform=lambda X: np.ma.array(X,mask=[[False,True,False]]))
        model=SimpleNamespace(predict=lambda X: [0])
        with self.assertRaisesRegex(ValueError,'Scaler'):
            predict_customer_clusters(model,scaler,rows)
        scaler.transform=lambda X:X
        model.predict=lambda X: np.ma.array([0],mask=True)
        with self.assertRaisesRegex(ValueError,'Model'):
            predict_customer_clusters(model,scaler,rows)
        model.predict=lambda X:np.ma.array([0],mask=False)
        self.assertEqual(predict_customer_clusters(model,scaler,rows),[0])
