# Model comparison on lixb123

Same grouped splits and the same `evaluate.py` for every model. Source runs: 20261209-2032-rf-lixb123, 20261209-2032-svm-lixb123, 20261209-2032-knn-lixb123, 20261209-2117-cnn_lstm-lixb123.

| Model | Split | Accuracy | Macro F1 | Fall sensitivity | False-alarm rate (fall-like) |
|---|---|---|---|---|---|
| rf | leave_one_room_out | 80.4% | 0.649 | 32.9% | 7.4% |
| rf | leave_one_participant_out | 82.2% | 0.676 | 35.2% | 7.4% |
| svm | leave_one_room_out | 49.0% | 0.456 | 55.7% | 53.5% |
| svm | leave_one_participant_out | 56.6% | 0.506 | 50.6% | 39.8% |
| knn | leave_one_room_out | 70.1% | 0.593 | 43.6% | 31.3% |
| knn | leave_one_participant_out | 70.1% | 0.610 | 51.0% | 37.6% |
| cnn_lstm | leave_one_room_out | 46.8% | 0.421 | 42.9% | 52.8% |
| cnn_lstm | leave_one_participant_out | 75.9% | 0.469 | 4.7% | 5.9% |

Public dataset result, not ours. Source: X. Li et al., Electronics 15(22), 5415, 2026, doi:10.3390/electronics15225415 (CC BY 4.0).
