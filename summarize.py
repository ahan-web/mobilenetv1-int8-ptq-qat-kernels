"""Summarize the archived results without a dataset, model or third-party package."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "reference"


def rows(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


selection = max(rows("epoch_selection"), key=lambda r: (int(r["sum_E_correct"]), -int(r["epochs"])))
epochs = selection["epochs"]
print("선택한 추가학습 에폭", epochs)
for name in ["validation_accuracy", "model_accuracy", "small_test"]:
    records = rows(name)
    if name == "validation_accuracy":
        records = [r for r in records if r["additional_epochs"] in ("0", epochs)]
    print(name)
    for role in ("A", "B", "C", "D", "E_shadow", "E"):
        group = [r for r in records if r["role"] == role]
        assert len(group) == (9 if role in ("B", "D", "E") else 3)
        accuracy = mean(int(r["correct"]) / int(r["samples"]) for r in group)
        print(f"  {role:8} {accuracy:.4%}")

pair = next(r for r in rows("test_pairs") if r["comparison"] == "E-D")
print("공식 테스트 E−D와 구간 (%p)", *(f"{float(pair[k]):+.4f}" for k in
                                ("difference_pp", "CI_low_pp", "CI_high_pp")))
for roles in [("B", "D"), ("E",)]:
    values = [float(r["SQNR_dB"]) for r in rows("own_errors") if r["role"] in roles]
    print(*roles, f"분류기 SQNR {min(values):.4f}~{max(values):.4f} dB")
residuals = rows("mean_residual_components")
print("평균 보정 후 MSE 감소", sum(float(r["residual_MSE_using_calibration_mean"]) < float(r["MSE"])
                              for r in residuals), "/", len(residuals))
kernels = rows("kernel_output_comparison")
for kernel in ("builtin", "XNNPACK"):
    def accuracy(role):
        return mean(float(r[kernel + "_accuracy_percent"]) for r in kernels if r["role"] == role)
    print(kernel, f"E−D {accuracy('E') - accuracy('D'):+.4f}%p")
changes = rows("prediction_changes")
assert sum(int(r["changed_predictions"]) for r in kernels) == len(changes)
ties = sum(r["builtin_probability_top_tie"] == "True" or r["XNNPACK_probability_top_tie"] == "True"
           for r in changes)
print("검증 쌍", sum(int(r["photos"]) for r in kernels), "예측 변경", len(changes), "동점 포함", ties)
