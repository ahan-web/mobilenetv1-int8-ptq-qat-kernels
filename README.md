MobileNetV1 on CIFAR-10: comparing INT8 PTQ and QAT under matched training budgets and tracing prediction changes across CPU kernels.

# MobileNetV1의 INT8 양자화와 추론 커널 비교

**Lower logit error did not guarantee higher accuracy.** Subtracting the mean error reduced [validation logit MSE](reference/mean_residual_components.csv) in **9/9 settings**, from **0.05796 to 0.05530** on average (−4.58%). [Accuracy](reference/confirmatory_CE_tests.csv) rose in five settings, fell in two and stayed flat in two. None of these accuracy changes was significant after Holm correction of the nine McNemar tests.

**With ten extra epochs on both paths**, ordinary fine-tuning followed by PTQ reached [90.3833% on the official test set](reference/model_accuracy.csv) and QAT reached **90.4433%**. The difference was **+0.0600 percentage points**. The [paired 95% interval](reference/test_pairs.csv) included zero (−0.0344 to +0.1544 points). This comparison used the original models without the diagnostic correction.

Run `python3 summarize.py` from the repository root to [summarize the archived CSVs](summarize.py) with the standard library. The script reads the stored interval. Repeating the [paired bootstrap](main/test/code/paired_statistics.py) would require the original per-image test predictions. [Full report in Korean (PDF)](docs/term-project-report.pdf)

## What changed on the validation set?

For the [correction analysis](analysis/code/stage2.py), I estimated each logit’s mean error relative to the corresponding FP32 model on 512 separately sampled training images. I subtracted it offline from the logits collected with XNNPACK for 5,000 validation images. The nine settings combine three training seeds with three paths at model sampling seed 0. Each row below averages the three training seeds. Changes use the ratio of unrounded means.

| INT8 path | Mean MSE before | Mean MSE after | Change |
| --- | ---: | ---: | ---: |
| B · Immediate PTQ | 0.03606 | 0.03446 | −4.44% |
| D · Fine-tuning then PTQ | 0.03574 | 0.03291 | −7.92% |
| E · QAT | 0.10207 | 0.09854 | −3.46% |

**Changing CPU kernels changed predictions.** On the same model files and images, [TFLite built-in kernels and XNNPACK](reference/kernel_output_comparison.csv) disagreed on **174 of 45,000 model–image pairs**. Of those, [148 had a tie for the highest probability](reference/prediction_changes.csv) on at least one side. The validation accuracy gap (E minus D) was −0.0067 percentage points with built-in kernels and +0.1467 with XNNPACK. These results concern output agreement. Device speed and memory use need separate measurements.

The official test comparison above averages three training seeds crossed with three sampling seeds per INT8 path. The interval resamples the same 10,000 images across fixed models and excludes variation from retraining.

## 공개본 참고문헌 안내

- 16쪽 [8]의 두 주소를 [STM32 이미지 분류 모델 양자화 가이드(고정본)](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/a07f68a173bb42169e0dea9dbe0ae3a73f9e35a3/image_classification/docs/README_QUANTIZATION.md)와 [ST Edge AI Core 4.1.0의 양자화 모델 지원 문서](https://dev.st.com/edge-ai-docs/st-edge-ai-core/4.1.0/en/docs/user-manual/core-quantization.html)로 갱신했다. PDF의 열람일은 제출 당시 자료를 기준으로 한다.
- 15쪽 [2]의 CVF 페이지에서 접근이 제한되면(HTTP 403) [같은 논문의 arXiv 사전 공개본](https://arxiv.org/abs/1712.05877)을 읽을 수 있다.

## 문제

양자화 인식 학습(QAT) 뒤에 정확도가 올랐다면, 양자화를 모사한 효과와 학습을 더 한 효과를 어떻게 구분할 수 있을까? 같은 정수 모델도 추론 커널을 바꾸면 예측이 달라지는지 함께 살펴봤다.

## 방법

CIFAR-10 학습 자료를 계층 표집으로 학습 45,000장과 검증 5,000장으로 나눴다. 공식 테스트 10,000장은 검증으로 모델을 선택하고 파일 해시를 고정한 뒤 평가했다.

- 주 실험은 너비 계수 0.5, 마지막 특징 맵 4×4인 MobileNetV1에 Cutout을 적용했다. 기준 모델은 100에폭 중 검증 정답 수가 가장 많은 시점을 사용했다.
- 학습 후 양자화(PTQ), 일반 추가학습 후 PTQ, QAT를 비교했다. 일반 추가학습과 QAT는 같은 체크포인트, 표본 순서와 증강을 사용했다. 5·10·20에폭 중 검증 QAT 정답 합계가 가장 큰 10에폭을 두 경로에 적용했다.
- 결과표의 경로는 다음과 같다. A는 추가학습 전 기준 FP32, B는 추가학습 없이 바로 적용한 PTQ, C는 일반 추가학습 FP32, D는 같은 예산의 일반 추가학습 후 PTQ, E는 QAT INT8이다. E_shadow는 QAT 뒤 가짜 양자화를 뺀 실수 모델이다. E−D는 QAT와 같은 예산의 일반 추가학습 후 PTQ의 차이다.
- 학습 시드 3개와 표집 시드 3개를 교차했다. 정수 모델은 9개 조합, 실수 모델은 학습 시드별 결과를 같은 비중으로 평균했다. 기본 캘리브레이션에는 학습 이미지 512장을 썼다. 합성곱 가중치는 채널별, 완전연결층 가중치는 텐서별로 양자화했다.
- 내부 오차 분석은 표집 시드 0에 고정했다. 분류기 입력과 로짓을 비교하고, 별도로 뽑은 학습 이미지 512장으로 추정한 평균 오차를 검증 로짓에서 뺐다. 내장 커널과 XNNPACK을 비교할 때는 같은 파일과 검증 이미지를 사용했다. 중간 텐서 보존으로 위임 구성이 바뀔 수 있어 기본 실행과 최종 출력이 일치하는지도 검사했다.

## 재현 방법

저장소 루트에서 다음 명령을 실행하면 포함된 CSV만으로 정확도, 오차와 커널 차이를 요약한다. 표준 라이브러리만 사용한다.

```bash
python3 summarize.py
python3 -B -m unittest test_summarize
```

GPU 재학습 전 과정은 이 사본에서 끝까지 재실행해 검증하지 않았다. 검증한 범위는 `summarize.py`로 포함된 CSV에서 결과표를 다시 계산한 것이다.

### 학습 환경

기록된 환경은 Linux x86-64의 WSL2와 Python 3.10.18이다. 학습에는 CUDA를 지원하는 GPU가 필요하다. 추론은 CPU에서 수행한다. 두 실험의 라이브러리가 달라 가상환경을 분리한다.

| 항목 | 주 실험과 커널 비교 | 작은 모델과 구조 예비 실험 |
|---|---|---|
| TensorFlow | 2.21.0 | 2.14.1 |
| 케라스 | tf-keras 2.21.0, 레거시 모드 | keras 2.14.0 |
| tensorflow-model-optimization | 0.8.1 | 0.7.5 |
| NumPy / SciPy | 1.26.4 / 1.15.3 | 1.26.4 / 1.12.0 |
| CUDA 런타임 / cuDNN | 12.9.79 / 9.27.0.42 | 11.8.89 / 8.7.0.84 |

### 데이터와 주 실험

CIFAR-10은 이 저장소에 재배포하지 않는다. [공식 배포처](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)에서 받은 압축 파일을 `cifar-10-python.tar.gz`로 저장소 루트에 두면, `prepare.py`가 SHA-256을 확인한 뒤 배치 파일만 꺼낸다. `prepare.py`는 파일을 내려받지 않는다. 분할에는 scikit-learn 1.4.2를 사용하며, 생성한 학습·검증 인덱스의 해시도 확인한다. 데이터와 학습 가중치는 포함하지 않는다.

```bash
python3.10 -m venv .venv-main
source .venv-main/bin/activate
python -m pip install -r requirements.txt
python prepare.py
bash run.sh train
bash run.sh calibration
bash run.sh test
bash run.sh kernels
deactivate
```

`train`은 학습, 변환, 검증, 모델 선택과 층별 진단을 수행한다. `calibration`은 표본 수와 클래스 균형을 바꾸는 별도 검증이다. `test`는 선택된 모델만 한 번 평가한다. `kernels`는 내장 커널의 출력을 수집한 뒤 XNNPACK의 출력과 비교한다. 이 분석은 주 실험에서 10에폭이 선택된 경우에만 실행한다.

학습 결과는 `main`, 커널별 결과는 `analysis` 아래에 생성된다. 최초 실행은 생성물이 없는 사본에서 시작한다. 기존 결과를 덮어쓰지 않도록 일부 단계는 출력 폴더가 있으면 중단한다. 장치와 빌드가 달라지면 모델 선택과 예측도 달라질 수 있다.

### 작은 모델과 구조 예비 실험

위에서 준비한 데이터를 공유한다. `pilot`은 특징 맵 크기를 비교하는 예비 실험이다. 작은 모델은 너비 계수 0.25로 100에폭까지 학습한 마지막 체크포인트를 사용한다. 10에폭 추가학습 결과에 5·20에폭 실험을 더해 비교했고 검증에서 5에폭을 선택했다.

```bash
python3.10 -m venv .venv-small
source .venv-small/bin/activate
python -m pip install -r small/requirements.txt
bash small/run.sh pilot
bash small/run.sh train
bash small/run.sh test
deactivate
```

## 결과

주 실험의 평균 정확도는 다음과 같다. E_shadow는 QAT 뒤 가짜 양자화를 뺀 실수 모델이며, 학습된 가중치와 배치 정규화 통계는 유지한다.

| 경로 | 검증 | 공식 테스트 |
|---|---:|---:|
| A · 추가학습 전 기준 FP32 | 90.5333% | 90.3900% |
| B · 추가학습 없이 바로 PTQ | 90.4511% | 90.3956% |
| C · 일반 추가학습 FP32 | 90.5133% | 90.4033% |
| D · 같은 예산의 일반 추가학습 후 PTQ | 90.4178% | 90.3833% |
| E_shadow · QAT 뒤 가짜 양자화를 뺀 실수 모델 | 90.4733% | 90.3233% |
| E · QAT INT8 | 90.5200% | 90.4433% |

공식 테스트에서 QAT와 같은 예산의 일반 추가학습 후 PTQ의 차이(E−D)는 **+0.0600%p**였다. 고정된 모델에 대해 같은 이미지를 짝지어 재표집한 95% 구간은 **[−0.0344, +0.1544]%p**로 0을 포함해 유의한 차이를 확인하지 못했다. 이 구간은 새로운 학습 시드에서 생길 변동을 포함하지 않는다.

검증 분류기에서 자기 실수 비교본 기준 신호 대 양자화 잡음비는 두 PTQ 경로가 32.5321~33.6047 dB, QAT가 28.4093~28.6498 dB였다. 평균 오차를 보정하면 9개 조건 모두 평균제곱오차가 줄었지만 정확도가 일관되게 오르지는 않았다.

표집 시드 0에서 검증 자료의 같은 차이(E−D)는 내장 커널에서 −0.0067%p, XNNPACK에서 +0.1467%p였다. 정수 모델과 이미지의 45,000쌍 중 174쌍의 예측이 바뀌었고, 이 중 148쌍은 적어도 한쪽 커널에서 최고 출력값이 동점이었다.

## 라이선스

코드는 MIT 라이선스로 제공한다. 데이터셋과 외부 라이브러리에는 각 배포처의 조건이 적용된다.
