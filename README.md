# 멀티모달 신호 동기화 기반 비침습 혈압 추정

[English](README.en.md)

자세한 내용은 함께 올려 둔 발표 자료를 참고해 주세요.

> 아래 수치는 최종 발표 자료 기준입니다. 이 저장소의 코드는 발표 뒤 계획(동맥압 파형 생성)으로 확장한 버전이라, SBP/DBP 예측과 Huber 손실 실험 코드는 포함되어 있지 않습니다.
&nbsp;<br>

## 📌 프로젝트 개요
VitalDB 데이터셋에서 **Time Series Transformer(TST)** 로 수축기 혈압(SBP)과 이완기 혈압(DBP)을 추정하는 end-to-end 파이프라인을 개발했습니다.



## 🛠️ 핵심 연구 포인트와 결정
* **결정 1: 박동(beat) 단위 특징 추출**
  - **HeartPy**로 ECG와 PPG의 피크를 검출해 **맥파 도달 시간(PAT, Pulse Arrival Time)** 시퀀스를 추출했습니다. Pan-Tompkins(PPG) · BioSPPy(ECG) 조합과 비교해 평균 MAE가 더 낮아(5.51 vs 5.66) HeartPy를 골랐습니다.
* **결정 2: 하이브리드 구조 (TST + MiniRocket)**
  - 국소적인 시간 패턴을 잡아내는 특징 추출기로 **MiniRocket**을 결합해, 기본 TST 모델 대비 **MAE를 13.67에서 5.51로** 줄였습니다.
* **결정 3: 이상치에 강한 학습**
  - 센서 잡음과 생리적 이상치의 영향을 줄이기 위해 **Huber Loss**를 적용해, 최종 MAE **4.87(SBP) / 4.25(DBP)** 를 달성했습니다.

## 📊 성능 시각화
- **예측 오차 분포:** 오차가 0 부근에 몰려 있어, 의료 AI 응용에서의 신뢰성을 확인했습니다.
  
<img width="453" height="350" alt="스크린샷 2026-01-06 055828" src="https://github.com/user-attachments/assets/9d6051b7-b709-4793-918e-36a600abbeb0" />
