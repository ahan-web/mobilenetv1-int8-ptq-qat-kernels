"""Summarize the archived results without a dataset, model or third-party package."""
import csv
from collections import Counter
from decimal import Decimal
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "reference"


def rows(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validation_grid(name, field="split", value="validation"):
    records = rows(name)
    expected = {(role, seed) for role in "BDE" for seed in "012"}
    if (len(records) != len(expected) or {(r["role"], r["seed"]) for r in records} != expected
            or any(r[field] != value for r in records)):
        raise ValueError(f"{name}: expected one {field}={value} row per B/D/E and seed 0/1/2")
    return records


selection = max(rows("epoch_selection"), key=lambda r: (int(r["sum_E_correct"]), -int(r["epochs"])))
epochs = selection["epochs"]
print("선택한 추가학습 에폭", epochs)
test_correct = {}
for name in ["validation_accuracy", "model_accuracy", "small_test"]:
    records = rows(name)
    if name == "validation_accuracy":
        records = [r for r in records if r["additional_epochs"] in ("0", epochs)]
    print(name)
    for role in ("A", "B", "C", "D", "E_shadow", "E"):
        group = [r for r in records if r["role"] == role]
        seeds = "012" if role in ("B", "D", "E") else [""]
        samples = 5000 if name == "validation_accuracy" else 10000
        expected_epochs = "5" if name == "small_test" else epochs
        if role in ("A", "B"):
            expected_epochs = "0"
        if (sorted((r["training_seed"], r["sampling_seed"]) for r in group)
                != [(t, s) for t in "012" for s in seeds]
                or any(r["additional_epochs"] != expected_epochs for r in group)
                or any(int(r["samples"]) != samples or not 0 <= int(r["correct"]) <= samples for r in group)):
            raise ValueError(f"{name}: invalid epochs, seeds or counts for {role}")
        correct = sum(int(r["correct"]) for r in group)
        if name == "model_accuracy":
            test_correct[role] = correct
        accuracy = correct / (len(group) * samples)
        print(f"  {role:8} {accuracy:.4%}")

pair, = (r for r in rows("test_pairs") if r["comparison"] == "E-D"
         and r["scope"] == "integrated_mean" and r["epochs"] == epochs)
difference = Decimal(test_correct["E"] - test_correct["D"]) * 100 / (9 * 10000)
low, high = Decimal(pair["CI_low_pp"]), Decimal(pair["CI_high_pp"])
if (difference != Decimal(pair["difference_pp"]) or pair["paired_images"] != "10000"
        or not low.is_finite() or not high.is_finite() or low > high):
    raise ValueError("Inconsistent E-D comparison or interval")
print("공식 테스트 E−D와 구간 (%p)", f"{difference:+.4f} {low:+.4f} {high:+.4f}")
for roles in [("B", "D"), ("E",)]:
    values = [float(r["SQNR_dB"]) for r in rows("own_errors") if r["role"] in roles]
    print(*roles, f"분류기 SQNR {min(values):.4f}~{max(values):.4f} dB")
residuals = validation_grid("mean_residual_components")
pairs = []
for r in residuals:
    before = Decimal(r["MSE"])
    after = Decimal(r["residual_MSE_using_calibration_mean"])
    if r["site"] != "fc" or not before.is_finite() or not after.is_finite() or before <= 0 or after < 0:
        raise ValueError("Expected classifier MSE > 0 and finite residual MSE >= 0")
    pairs.append((r["role"], before, after))
print("평균 보정 후 MSE 감소", sum(y < x for _, x, y in pairs), "/", len(pairs))
for role in ("B", "D", "E", "All"):
    group = [(x, y) for label, x, y in pairs if role == "All" or label == role]
    before = mean(x for x, y in group)
    after = mean(y for x, y in group)
    print(f"  {role} {before:.5f} -> {after:.5f} ({after / before - 1:+.2%})")

corrections = validation_grid("confirmatory_CE_tests", "comparison", "classifier_mean_correction_minus_observed")
net = []
for r in corrections:
    gained, lost = int(r["wrong_to_correct"]), int(r["correct_to_wrong"])
    if (min(gained, lost) < 0 or gained + lost > 5000
            or not isclose(float(r["accuracy_change_pp"]), (gained - lost) * 100 / 5000,
                           rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Inconsistent correction counts or accuracy change")
    net.append(gained - lost)
print("보정 후 정확도 상승/하락/동일", sum(n > 0 for n in net), sum(n < 0 for n in net), net.count(0))

kernels = validation_grid("kernel_output_comparison")
for kernel in ("builtin", "XNNPACK"):
    def accuracy(role):
        return mean(float(r[kernel + "_accuracy_percent"]) for r in kernels if r["role"] == role)
    print(kernel, f"E−D {accuracy('E') - accuracy('D'):+.4f}%p")
changes = rows("prediction_changes")
expected = {(r["role"], r["seed"]): int(r["changed_predictions"]) for r in kernels}
observed = Counter((r["role"], r["seed"]) for r in changes)
if (any(int(r["photos"]) != 5000 for r in kernels) or observed != Counter(expected)
        or len({(r["role"], r["seed"], int(r["split_position"])) for r in changes}) != len(changes)
        or any(r["split"] != "validation" or not 0 <= int(r["split_position"]) < 5000 for r in changes)
        or any(r[k + "_probability_top_tie"] not in ("True", "False")
               for r in changes for k in ("builtin", "XNNPACK"))):
    raise ValueError("Prediction changes do not match the validation comparisons")
ties = sum(r["builtin_probability_top_tie"] == "True" or r["XNNPACK_probability_top_tie"] == "True"
           for r in changes)
print("검증 쌍", sum(int(r["photos"]) for r in kernels), "예측 변경", len(changes), "동점 포함", ties)
