# grid-aware-ai-training-sim

AI 데이터센터의 학습 작업을 계통 신호에 맞춰 옮기는 '계통 연동 학습 스케줄러'의 간이 시뮬레이션입니다.
제3회 스마트그리드 아이디어 공모전 응모작 「남는 햇빛으로 AI를 학습시키는 데이터센터」의 재현용 코드입니다.

- 가상 AI 데이터센터: GPU 8,000개(최대 약 12MW), 5분 단위, 21일(앞 7일 워밍업, 뒤 14일 집계)
- 실시간 추론(Flex 0)은 항상 우선, 학습 작업은 마감 여유 등급(Flex 0/1/2)에 따라 마감 안에서만 이동
- 증대 창(플러스DR): 미뤄 둔 작업을 일괄 시작 / 감축 창(감축DR): 체크포인트 일시정지·전력상한 60%
- 평소에는 전력상한을 걸지 않음
- 같은 작업열·같은 신호에서 기존 스케줄러(빈 GPU가 있으면 바로 실행)와 비교

연구용 간이 모델이며 실측이 아닙니다. 모든 수치는 코드의 가정(작업 분포, GPU 전력, 체크포인트 손실 등)에 따라 달라집니다.

## 실행

```bash
pip install numpy matplotlib
python sim/sim2.py 1                          # 시드 1, 기본(가동률 약 47%)
RATE=2.7 python sim/sim2.py 7                 # 가동률 약 74%
RATE=2.7 REDH=4 python sim/sim2.py 1          # 감축 창 4시간
RATE=2.7 RANDRED=1 python sim/sim2.py 1       # 무작위 감축 지시(주 2회, 1~4시간)
RATE=3.2 RANDRED=1 NOHOLD=1 python sim/sim2.py 1   # 고가동률 감축 전용 모드
python sim/sweep.py                           # 가동률·Flex 0 비중 민감도(시드 10개)
python plot2.py                               # 그림(sim/v2 결과 필요)
```

환경 변수: `RATE`(시간당 작업 도착), `F0`(Flex 0 비중), `RES`(Flex 0 예약 GPU 비율), `REDH`(감축 창 시간), `RANDRED`, `NOHOLD`, `RAMP`(5분당 유연 작업 시작 GPU 상한, 소프트 스타트), `OUT`(출력 접두어).

## 작성
연세대학교 의공학과 박형빈
