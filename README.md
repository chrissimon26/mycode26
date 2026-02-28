# 한국어 → 영어 번역기 (Attention 기반 Seq2Seq)

Bahdanau Attention을 적용한 Seq2Seq 모델로 한국어 문장을 영어로 번역하는 프로젝트입니다.

---

## 프로젝트 구조

```
seq2seq_project/
├── seq2seq_kor_eng.ipynb          ← 과제 메인 노트북 (한영 번역기)
├── seq2seq_attention_local.ipynb  ← 참고용 (영스페인어 번역 실습)
├── seq2seq_attention_colab.ipynb  ← 원본 Colab 파일
├── run_jupyter.sh                 ← Docker GPU 환경 실행 스크립트
├── venv/                          ← Python 가상환경
└── datasets/                      ← 다운로드된 데이터셋
```

---

## 전체 흐름 (Flowchart)

```mermaid
flowchart TD
    A([시작]) --> B[Step 1\n데이터 다운로드\nkorean-parallel-corpora]
    B --> C[Step 2\n데이터 정제]

    C --> C1[중복 제거\nset 자료형 활용]
    C --> C2[전처리\n영어: 소문자·구두점 분리\n한국어: 한글만 유지]
    C --> C3[길이 필터링\n토큰 40개 이하만 선별]

    C1 & C2 & C3 --> D[Step 3\n토큰화]

    D --> D1[영어\nsplit + start/end 토큰]
    D --> D2[한국어\nMeCab 형태소 분석]
    D1 & D2 --> D3[단어장 구축\nword2idx / idx2word]
    D3 --> D4[KorEngDataset\n+ DataLoader]

    D4 --> E[Step 4\n모델 설계]

    E --> E1[BahdanauAttention]
    E --> E2[Encoder\nGRU]
    E --> E3[Decoder\nGRU + Attention]
    E1 & E2 & E3 --> E4[Seq2SeqAttention]

    E4 --> F[Step 5\n훈련\nAdam + CrossEntropyLoss\n20 Epochs]

    F --> G[Step 6\n번역 및 시각화]
    G --> G1[translate 함수\n한국어 → 영어]
    G --> G2[Attention Map\n시각화]

    G1 & G2 --> H([완료\n과제 예문 제출])

    style A fill:#4CAF50,color:#fff
    style H fill:#4CAF50,color:#fff
    style E4 fill:#2196F3,color:#fff
```

---

## 모델 구조 (Structure Chart)

```mermaid
graph TD
    subgraph INPUT["입력"]
        KOR["한국어 문장\n오바마는 대통령이다."]
    end

    subgraph PREPROC["전처리"]
        MECAB["MeCab 형태소 분석\n오바마 / 는 / 대통령 / 이 / 다 / ."]
        EMBED_SRC["Embedding Layer\n각 형태소 → 256차원 벡터"]
        MECAB --> EMBED_SRC
    end

    subgraph ENCODER["Encoder (GRU)"]
        GRU_ENC["GRU\nhidden_dim=512"]
        H1["h₁"]
        H2["h₂"]
        H3["h₃"]
        HN["hₙ"]
        GRU_ENC --> H1 & H2 & H3 & HN
    end

    subgraph ATTENTION["BahdanauAttention"]
        W1["W1 · hᵢ\nEncoder 변환"]
        W2["W2 · sₜ\nDecoder 변환"]
        TANH["tanh(W1·hᵢ + W2·sₜ)"]
        SOFTMAX["Softmax\n→ 가중치 αᵢ"]
        CONTEXT["Context Vector\nc = Σ αᵢhᵢ"]
        W1 & W2 --> TANH --> SOFTMAX --> CONTEXT
    end

    subgraph DECODER["Decoder (GRU)"]
        EMBED_TRG["Embedding\n이전 예측 단어"]
        GRU_DEC["GRU\nhidden_dim=512"]
        FC["FC Layer\nhidden + context → output_dim"]
        SOFTMAX2["Softmax\n→ 단어 확률"]
        EMBED_TRG --> GRU_DEC --> FC --> SOFTMAX2
    end

    subgraph OUTPUT["출력"]
        ENG["영어 번역\nobama is the president ."]
    end

    KOR --> MECAB
    EMBED_SRC --> GRU_ENC
    H1 & H2 & H3 & HN --> W1
    GRU_DEC --> W2
    CONTEXT --> FC
    SOFTMAX2 --> ENG

    style ATTENTION fill:#FFF3E0
    style ENCODER fill:#E3F2FD
    style DECODER fill:#F3E5F5
```

---

## Seq2Seq 동작 원리

```mermaid
sequenceDiagram
    participant KOR as 한국어 입력
    participant ENC as Encoder (GRU)
    participant ATT as BahdanauAttention
    participant DEC as Decoder (GRU)
    participant ENG as 영어 출력

    KOR->>ENC: 형태소 토큰 입력
    ENC->>ENC: 각 토큰 순서대로 처리
    ENC->>DEC: 모든 hidden states (h₁~hₙ) 전달
    ENC->>DEC: 마지막 hidden state 전달

    loop 매 time-step마다
        DEC->>ATT: 현재 hidden state sₜ 전달
        ATT->>ENC: 어떤 입력 단어에 집중할지 질문
        ATT->>DEC: Context vector cₜ 반환
        DEC->>ENG: 다음 단어 예측
        ENG->>DEC: 예측 단어를 다음 입력으로 사용
    end
```

---

## 과제 번역 예문

| 번호 | 한국어 입력 | 예상 영어 출력 |
|------|------------|--------------|
| K1 | 오바마는 대통령이다. | obama is the president . `<end>` |
| K2 | 시민들은 도시 속에 산다. | people are victims of the city . `<end>` |
| K3 | 커피는 필요 없다. | the price is not enough . `<end>` |
| K4 | 일곱 명의 사망자가 발생했다. | seven people have died . `<end>` |

---

## 환경 설정

### PyCharm (CPU)
```bash
# 가상환경 활성화
source ~/PyCharmMiscProject/seq2seq_project/venv/bin/activate

# 의존 패키지
pip install torch sentencepiece pandas numpy scikit-learn tqdm matplotlib konlpy python-mecab-ko jupyter
```

### Docker (GPU)
```bash
# GPU 환경 JupyterLab 실행
bash ~/PyCharmMiscProject/seq2seq_project/run_jupyter.sh

# 브라우저에서 접속
# http://127.0.0.1:8888
```

---

## 핵심 하이퍼파라미터

| 파라미터 | 값 | 설명 |
|---------|-----|------|
| `EMB_DIM` | 256 | 임베딩 차원 |
| `HID_DIM` | 512 | GRU hidden 차원 |
| `MAX_LEN` | 40 | 최대 토큰 길이 |
| `BATCH_SIZE` | 64 | 배치 크기 |
| `EPOCHS` | 20 | 학습 에포크 |
| `lr` | 1e-3 | 학습률 |
