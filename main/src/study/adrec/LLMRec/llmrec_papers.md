# 광고추천 LLM 백본 도입을 위한 논문 목록

## 배경

광고추천 업무에 LLM 모델을 백본으로 도입하기 위해 관련 논문을 조사합니다.
선정 기준은 **인용수**, **출처 기관**(빅테크, 유명 대학), **학회·학술지 게재 여부** 세 가지입니다.

### 출처

| 출처 | 내용 |
|---|---|
| 자체 조사 | 기준에 맞는 논문을 직접 검색 |
| 아지트 "추천 스터디" | louie.kim의 2024~2026년 글 56개에서 뽑은 논문 중 LLM·생성형 백본 관련 논문 |
| 위키 `study.` 하위 페이지 | 위 스터디 논문 중 직접 자세히 스터디한 논문 (표의 ✓) |
| 노션 서베이 | "대규모 언어 모델 기반 추천 시스템: LLM의 역할과 아이템 표현에 따른 서베이"의 참고문헌 |

### 분류 방식

**LLM 적용 방식**으로 나눕니다. 광고와 일반 추천은 같은 기법을 공유하므로 도메인으로는 나누지 않고, 광고 시스템에 직접 적용한 논문만 표의 "광고" 열에 표시했습니다.

| 적용 방식 | 정의 |
|---|---|
| 시맨틱 ID | 아이템을 토큰열(Semantic ID)로 바꿔 모델이 직접 생성하거나 입력으로 사용 |
| 점수화 | 모델이 후보나 카탈로그 전체에 점수를 매김 |
| 텍스트 생성 | LLM이 아이템명, 의도, 예/아니오 같은 텍스트를 생성 |
| 보조 신호 (Enhancer) | 기존 추천 모델은 유지하고 LLM 임베딩·지식을 피처로 투입 |
| 페르소나·에이전트 | LLM이 사용자를 대신하거나 대화·도구 호출·설명으로 추천을 이끎 |
| 서빙·스케일링 | 적용 방식보다 대형 모델의 확장, 증류, 서빙이 주제 |

각 장 첫머리의 "1차 참고 논문"은 인용수, 출처 기관, 게재처 세 기준으로 그 장에서 고른 것입니다. 편수는 고정하지 않고, 인용 100회 이상이면서 게재됐거나 빅테크 출처인 논문을 장당 최대 6편까지 넣었습니다. 광고 관련성이나 스터디 여부는 반영하지 않았고, 광고 논문은 표 아래에 따로 언급했습니다.

한 논문이 두 방식에 걸치면 주된 방식 하나에만 넣었습니다. 서베이(7장)와 평가·신뢰도(8장)는 적용 방식과 무관해 따로 뒀습니다.

### 표 읽는 법

- **인용**과 **게재처**는 Semantic Scholar 조회값입니다 (조회일 2026-11-26 ~ 2026-11-27).
- **기관**은 원문 확인 없이 기재한 것이 많습니다. 스터디 메모에서 가져온 추정은 "(메모 기준)"으로 표기했습니다.
- **검증**은 논문의 주된 근거입니다. "배포"는 사내 로그와 온라인 A/B·실배포, "공개"는 공개 벤치마크입니다. 본문을 확인하지 않고 적은 것이 많아 확인이 필요합니다.
- **광고 ✓** 는 광고 시스템을 대상으로 한 논문입니다 (11편). 입찰·과금, 광고주 관점의 안정성, 희소하고 늦게 들어오는 전환 신호, 실시간 경매의 지연시간 예산 같은 광고 고유의 제약을 다룹니다. 표시가 없는 논문은 피드·영상·커머스·음악 추천이나 공개 벤치마크 기반 연구라서, 광고에 쓸 때는 이 제약에 맞게 고쳐야 합니다.
- **스터디 ✓** 는 위키에서 직접 스터디한 논문입니다. 대부분 2026년 논문이라 인용수 기준을 적용하지 않고 "기관 + 직접 검토"로 포함했습니다.
- 논문 이름 뒤의 **†** 는 적용 방식 배정이 애매한 논문입니다. 초록 수준의 이해로 배정했습니다.
- 온라인 A/B 성과는 모두 각 회사의 자체 보고 수치입니다.

---

## 1. 시맨틱 ID

### 1차 참고 논문

| 순서 | 논문 | 기관 | 게재처 | 인용 | 선정 이유 |
|---|---|---|---|---|---|
| 1 | [TIGER](https://arxiv.org/abs/2305.05065) | Google | NeurIPS | 558 | 세 기준 모두 충족. 이후 생성형 추천 대부분이 전제로 삼는 Semantic ID 개념의 출발점 |
| 2 | [LC-Rec](https://arxiv.org/abs/2311.09049) | Renmin Univ. | ICDE | 534 | 학계 논문 중 인용 최상위. 협업 신호를 Semantic ID 인덱스로 LLM에 넣는 방법 |
| 3 | [OneRec](https://arxiv.org/abs/2502.18965) | Kuaishou | arXiv | 407 | 미게재지만 2025년 논문 중 인용수가 압도적. 검색·랭킹을 단일 생성 모델로 통합한 배포 사례 |
| 4 | [Semantic ID 랭킹](https://arxiv.org/abs/2306.08121) | Google | RecSys | 140 | 세 기준 모두 충족. 생성이 아니라 랭킹 입력으로 쓰는 경로의 대표작 |
| 5 | [Long Semantic IDs in Parallel](https://arxiv.org/abs/2506.05781) | Meta 산학 (메모 기준) | KDD | 137 | 2025년 게재 논문 중 인용 최상위. 자기회귀 디코딩의 지연시간 문제를 다룸 |

광고 논문 중에서는 GPR(Tencent·Tsinghua, KDD, 48)이 세 기준을 가장 잘 충족합니다.

### 생성 시스템

아이템의 Semantic ID를 모델이 직접 생성해 리트리벌이나 랭킹을 수행합니다.

| 논문 | 기관 | 게재처 | 인용 | 검증 | 광고 | 스터디 | 내용 |
|---|---|---|---|---|---|---|---|
| [TIGER](https://arxiv.org/abs/2305.05065) (2023) | Google | NeurIPS | 558 | 공개 | | | Semantic ID 기반 생성 리트리벌의 출발점 |
| [OneRec](https://arxiv.org/abs/2502.18965) (2025) | Kuaishou | arXiv | 407 | 배포 | | ✓ | 검색·랭킹 통합 생성 모델 |
| [Long Semantic IDs in Parallel](https://arxiv.org/abs/2506.05781) (2025) | Meta 산학 (메모 기준) | KDD | 137 | 공개 | | | 긴 Semantic ID 병렬 생성 |
| [COBRA](https://arxiv.org/abs/2503.02453) (2025) | Baidu | NeurIPS (확인 필요) | 104 | 배포 | | | 희소 ID + 밀집 벡터 결합 생성 |
| [OneRec-Think](https://arxiv.org/abs/2510.11639) (2025) | Kuaishou | ACL | 104 | 배포 | | | 생성 추천에 텍스트 내 추론 결합 |
| [GRID 핸드북](https://arxiv.org/abs/2507.22224) (2025) | Snap | CIKM | 78 | 공개 | | | Semantic ID 생성 추천 실무 가이드, 오픈소스 |
| [PLUM](https://arxiv.org/abs/2510.07784) (2025) | Google/YouTube | WWW (확인 필요) | 76 | 배포 | | | 사전학습 LLM을 산업 생성 추천에 적응 |
| [Semantic IDs for Joint Search and Rec](https://arxiv.org/abs/2508.10478) (2025) | Spotify | RecSys | 48 | 미확인 | | | 검색·추천 공용 Semantic ID |
| [GPR](https://arxiv.org/abs/2511.10138) (2025) | Tencent, Tsinghua | KDD | 48 | 배포 | ✓ | | 검색·랭킹 캐스케이드를 단일 생성 모델로 대체, Weixin Channels 광고 전면 배포 |
| [LIGER](https://arxiv.org/abs/2411.18814) (2024) | Meta | TMLR | 44 | 공개 | | | 생성 리트리벌과 밀집 리트리벌 통합 |
| [OneRec Technical Report](https://arxiv.org/abs/2506.13695) (2025) | Kuaishou | arXiv | 37 | 배포 | | | OneRec 전체 시스템 기술 보고서 |
| [OneRec-V2](https://arxiv.org/abs/2508.20900) (2025) | Kuaishou | arXiv | 34 | 배포 | | | OneRec 후속 버전 |
| [GR4AD](https://arxiv.org/abs/2602.22732) (2026) | Kuaishou | KDD | 31 | 배포 | ✓ | | 대규모 광고용 실시간 생성 추천 |
| [GRAM](https://arxiv.org/abs/2504.01403) (2025) | JD.com | WWW | 30 | 배포 | | | 이커머스 생성 리트리벌·정렬 |
| [EGA-V2](https://arxiv.org/abs/2505.17549) (2025) | Meituan | arXiv | 28 | 배포 | ✓ | | 광고 생성·배치·과금까지 엔드투엔드 |
| [STATIC (Vectorizing the Trie)](https://arxiv.org/abs/2602.22647) (2026) | Google/YouTube | KDD | 26 | 배포 | | ✓ | LLM 생성 리트리벌의 제약 디코딩 가속 |
| [LEADRE](https://arxiv.org/abs/2411.13789) (2024) | Tencent | VLDB | 12 | 배포 | ✓ | | LLM 기반 디스플레이 광고 생성 리트리벌 |
| [GLIDE](https://arxiv.org/abs/2603.17540) (2026) | Spotify | arXiv | 9 | 배포 | | ✓ | Semantic ID 생성 리트리벌 팟캐스트 배포 |
| [NEO](https://arxiv.org/abs/2603.17533) (2026) | Spotify | arXiv | 7 | 미확인 | | ✓ | 사전학습 LLM 하나로 검색·추천·추론 통합 |

### 랭킹 입력으로 활용

Semantic ID를 생성하지 않고 랭킹 모델의 입력 표현으로 씁니다.

| 논문 | 기관 | 게재처 | 인용 | 검증 | 광고 | 스터디 | 내용 |
|---|---|---|---|---|---|---|---|
| [Semantic ID 랭킹](https://arxiv.org/abs/2306.08121) (2023) | Google | RecSys | 140 | 배포 | | | 랭킹에서 Semantic ID 일반화 |
| [Semantic ID 임베딩 안정성](https://arxiv.org/abs/2504.02137) (2025) | Meta | RecSys | 47 | 배포 | | | Semantic ID로 임베딩 표현 안정화 |
| [Farewell to Item IDs](https://arxiv.org/abs/2601.22694) (2026) | ByteDance | arXiv | 5 | 배포 | | ✓ | 대형 랭킹 모델에서 ID를 시맨틱 토큰으로 대체 |

### 개별 기법과 분석

Semantic ID 생성, 디코딩, 학습 안정성처럼 생성형 백본을 만들 때 부딪히는 개별 문제를 다룹니다.

| 논문 | 기관 | 게재처 | 인용 | 검증 | 광고 | 스터디 | 내용 |
|---|---|---|---|---|---|---|---|
| [LC-Rec](https://arxiv.org/abs/2311.09049) (2023) | Renmin Univ. | ICDE | 534 | 공개 | | | 협업 시맨틱을 담은 아이템 인덱스를 LLM에 통합 |
| [How Well Does GR Generalize?](https://arxiv.org/abs/2603.19809) (2026) | 미확인 | arXiv | 10 | 공개 | | ✓ | 생성형 추천의 암기 대 일반화 분석 |
| [R3-VAE](https://arxiv.org/abs/2604.11440) (2026) | ByteDance | arXiv | 6 | 미확인 | | ✓ | Semantic ID 학습 안정화와 품질 지표 |
| [Catalog-Native LLM](https://arxiv.org/abs/2510.05125) † (2025) | Roblox, Maryland, Cambridge | ICLR 2026 | 5 | 공개 | | ✓ | 아이템 ID를 별도 방언으로 다루는 MoE 구조 |
| [IntRR](https://arxiv.org/abs/2602.20704) (2026) | Alibaba | arXiv | 3 | 공개 | | ✓ | Semantic ID 재분배와 길이 축소 |
| [PrefixMem (LLMs Need Encoders)](https://arxiv.org/abs/2606.00324) (2026) | Pinterest | arXiv | 3 | 미확인 | | ✓ | LLM의 Semantic ID 입력 인코더 |
| [MuonRec](https://arxiv.org/abs/2603.00416) (2026) | Kuaishou 산학 (메모 기준) | arXiv | 2 | 공개 | | ✓ | 생성형 추천에 Muon 옵티마이저 적용 |
| [FAIR](https://arxiv.org/abs/2512.11254) (2025) | Huawei Noah's Ark | arXiv | 0 | 공개 | | ✓ | 생성형 추천의 어텐션 노이즈 완화 |
| APAO (2026) | Tsinghua (메모 기준) | 미확인 | 미확인 | 공개 | | ✓ | 생성형 추천의 학습·추론 불일치 해소 |

## 2. 점수화

### 1차 참고 논문

| 순서 | 논문 | 기관 | 게재처 | 인용 | 선정 이유 |
|---|---|---|---|---|---|
| 1 | [HSTU](https://arxiv.org/abs/2402.17152) | Meta | ICML | 436 | 세 기준 모두 충족. 조 단위 파라미터 생성 추천을 실배포한 사례 |
| 2 | [Recformer](https://arxiv.org/abs/2305.13731) | UCSD, Amazon | KDD | 445 | 세 기준 모두 충족. 아이템을 텍스트로 표현해 언어 모델로 점수화 |
| 3 | [UniSRec](https://arxiv.org/abs/2206.05941) | Renmin Univ. | KDD | 445 | 세 기준 모두 충족. 텍스트 기반 범용 시퀀스 표현의 출발점 |
| 4 | [MTGR](https://arxiv.org/abs/2505.18654) | Meituan | CIKM | 146 | 세 기준 모두 충족. 기존 랭킹 피처를 유지한 채 생성형 구조로 확장한 배포 사례 |
| 5 | [HLLM](https://arxiv.org/abs/2409.12740) | ByteDance | arXiv | 143 | 미게재지만 빅테크 논문이고 인용 100회 이상. 사전학습 LLM을 아이템·유저 인코더로 쓰는 계층 구조 |

광고 논문 중에서는 LLaTTE(Meta, KDD, 22)가 세 기준을 가장 잘 충족합니다.

### 전체 목록

| 논문 | 기관 | 게재처 | 인용 | 검증 | 광고 | 스터디 | 내용 |
|---|---|---|---|---|---|---|---|
| [Recformer](https://arxiv.org/abs/2305.13731) (2023) | UCSD, Amazon | KDD | 445 | 공개 | | | 아이템을 텍스트로 표현한 언어 모델 기반 시퀀셜 추천 |
| [UniSRec](https://arxiv.org/abs/2206.05941) (2022) | Renmin Univ. | KDD | 445 | 공개 | | | 텍스트 기반 범용 시퀀스 표현 |
| [HSTU](https://arxiv.org/abs/2402.17152) (2024) | Meta | ICML | 436 | 배포 | | ✓ | 조 단위 파라미터 생성 추천 |
| [MTGR](https://arxiv.org/abs/2505.18654) † (2025) | Meituan | CIKM | 146 | 배포 | | | 산업 규모 생성 추천 프레임워크 |
| [HLLM](https://arxiv.org/abs/2409.12740) (2024) | ByteDance | arXiv | 143 | 배포 | | | 아이템 LLM + 유저 LLM 계층 구조 |
| [OnePiece](https://arxiv.org/abs/2509.18091) † (2025) | Shopee | KDD | 46 | 배포 | | | 캐스케이드 랭킹에 컨텍스트 엔지니어링·추론 도입 |
| [HyFormer](https://arxiv.org/abs/2601.12681) (2026) | ByteDance | SIGIR | 35 | 배포 | | ✓ | 시퀀스 모델링과 피처 인터랙션 통합 |
| [LUM](https://arxiv.org/abs/2502.08309) (2025) | Alibaba | WSDM | 33 | 배포 | | | 3단계 대형 유저 모델 |
| [LLaTTE](https://arxiv.org/abs/2601.20083) † (2026) | Meta | KDD | 22 | 배포 | ✓ | | LLM식 시퀀스 모델의 광고 스케일링 법칙, 다단계 구조 |
| [360Brew](https://arxiv.org/abs/2501.16450) (2025) | LinkedIn | arXiv | 15 | 배포 | | | 디코더 전용 LLM 하나로 랭킹 전체 대체 |
| [URM](https://arxiv.org/abs/2502.03041) † (2025) | Alibaba | CIKM | 13 | 배포 | | | LLM을 범용 리트리버로 |
| [RecGPT](https://arxiv.org/abs/2506.06270) † (2025) | HKU | EMNLP | 13 | 공개 | | | 시퀀셜 추천 파운데이션 모델 |
| [LFM4Ads](https://arxiv.org/abs/2508.14948) † (2025) | Tencent | CIKM | 7 | 배포 | ✓ | | 광고용 대형 파운데이션 모델 |
| [MixLM](https://arxiv.org/abs/2512.07846) (2025) | LinkedIn | KDD | 6 | 배포 | | | 텍스트·임베딩 혼합 입력으로 LLM 랭킹 고처리량 서빙 |
| [SORT](https://arxiv.org/abs/2603.03988) (2026) | Alibaba | CIKM | 5 | 배포 | | ✓ | 산업 규모 랭킹 트랜스포머 |
| [Token Factory](https://arxiv.org/abs/2606.19635) † (2026) | Google | RecSys | 3 | 배포 | | ✓ | 대형 추천 모델에 다양한 신호를 토큰으로 통합 |
| [Feed SR](https://arxiv.org/abs/2602.12354) (2026) | LinkedIn | CIKM | 3 | 배포 | | ✓ | 피드 랭킹용 산업 규모 시퀀셜 추천 |
| [GenRec](https://arxiv.org/abs/2608.10257) (2026) | Netflix | arXiv | 미확인 | 배포 | | | 사내 파운데이션 LLM을 후학습한 전체 카탈로그 랭커, 배치 지면 A/B에서 핵심 지표 +0.006% |

## 3. 텍스트 생성

### 1차 참고 논문

| 순서 | 논문 | 기관 | 게재처 | 인용 | 선정 이유 |
|---|---|---|---|---|---|
| 1 | [P5](https://arxiv.org/abs/2203.13366) | Rutgers | RecSys | 1,143 | 전체 목록에서 인용 최상위. 추천을 텍스트 생성 문제로 바꾼 출발점 |
| 2 | [TALLRec](https://arxiv.org/abs/2305.00447) | USTC, NUS | RecSys | 982 | 세 기준 모두 충족. LLM을 추천용으로 파인튜닝하는 표준 방법 |
| 3 | [LLM은 제로샷 랭커](https://arxiv.org/abs/2305.08845) | Renmin Univ., UCSD | ECIR | 711 | 세 기준 모두 충족. 파인튜닝 없이 LLM이 할 수 있는 것과 한계를 정리 |
| 4 | [InstructRec](https://arxiv.org/abs/2305.07001) | Renmin Univ. | ACM TOIS | 444 | 세 기준 모두 충족, 저널 게재. 추천을 지시문 따르기로 정식화 |
| 5 | [M6-Rec](https://arxiv.org/abs/2205.08084) | Alibaba | arXiv | 328 | 미게재지만 빅테크 논문이고 인용 300회 이상. 이 장에서 유일한 산업 배포 사례 |
| 6 | [CoLLM](https://arxiv.org/abs/2310.19488) | USTC | IEEE TKDE | 269 | 세 기준 모두 충족, 저널 게재. 협업 임베딩을 LLM 입력에 통합 |

광고 논문 중에서는 RARE(Tencent, EMNLP, 18)가 세 기준을 가장 잘 충족합니다.

### 전체 목록

| 논문 | 기관 | 게재처 | 인용 | 검증 | 광고 | 스터디 | 내용 |
|---|---|---|---|---|---|---|---|
| [P5](https://arxiv.org/abs/2203.13366) (2022) | Rutgers | RecSys | 1,143 | 공개 | | | 추천 과제를 텍스트 생성 문제로 통합 |
| [TALLRec](https://arxiv.org/abs/2305.00447) (2023) | USTC, NUS | RecSys | 982 | 공개 | | | LLM을 추천용으로 효율적으로 파인튜닝 |
| [LLM은 제로샷 랭커](https://arxiv.org/abs/2305.08845) (2023) | Renmin Univ., UCSD | ECIR | 711 | 공개 | | | 프롬프트만으로 후보 순위 매기기 |
| [InstructRec](https://arxiv.org/abs/2305.07001) (2023) | Renmin Univ. | ACM TOIS | 444 | 공개 | | | 추천을 지시문 따르기로 정식화 |
| [M6-Rec](https://arxiv.org/abs/2205.08084) (2022) | Alibaba | arXiv | 328 | 배포 | | | 생성형 사전학습 언어 모델 기반 개방형 추천 |
| [CoLLM](https://arxiv.org/abs/2310.19488) (2023) | USTC | IEEE TKDE | 269 | 공개 | | | 협업 임베딩을 LLM 입력에 통합 |
| [BIGRec](https://arxiv.org/abs/2308.08434) (2023) | USTC, NUS | ACM TORS | 238 | 공개 | | | LLM 생성 결과를 실제 아이템에 접지 |
| [LLaRA](https://arxiv.org/abs/2312.02445) (2023) | USTC, NUS | SIGIR | 200 | 공개 | | | 시퀀셜 추천기 표현을 LLM 프롬프트에 결합 |
| [RARE](https://arxiv.org/abs/2504.01304) (2025) | Tencent | EMNLP | 18 | 배포 | ✓ | | LLM이 상업 의도를 생성해 검색광고 리트리벌 |
| [Token-Efficient Item Representation via Images](https://arxiv.org/abs/2503.06238) (2025) | KAIST, UCSD | ICLR 2026 | 3 | 공개 | | ✓ | 이미지로 아이템을 표현해 토큰 절약 |
| [LLM Retrieval for Ad Recommendations](https://arxiv.org/abs/2605.21969) † (2026) | Meta | arXiv | 0 | 미확인 | ✓ | ✓ | LLM 기반 광고 후보 생성으로 안정성·예측 가능성 확보 |

## 4. 보조 신호 (Enhancer)

기존 랭킹 모델을 유지하면서 도입하는 경로라서, 첫 단계로 현실적인 선택지입니다.

### 1차 참고 논문

| 순서 | 논문 | 기관 | 게재처 | 인용 | 선정 이유 |
|---|---|---|---|---|---|
| 1 | [RLMRec](https://arxiv.org/abs/2310.15950) | HKU | WWW | 520 | 이 장에서 인용 최상위. LLM 표현으로 협업 필터링을 보강 |
| 2 | [KAR](https://arxiv.org/abs/2306.10933) | Huawei, SJTU | RecSys | 241 | 세 기준 모두 충족. 공개 벤치마크와 프로덕션 A/B를 함께 보고한 저위험 도입 경로 |
| 3 | [LLM-ESR](https://arxiv.org/abs/2405.20646) | CityU HK | NeurIPS | 184 | 세 기준 모두 충족. LLM 임베딩으로 롱테일 문제를 보강 |
| 4 | [LLMEmb](https://arxiv.org/abs/2409.19925) | CityU HK | AAAI | 105 | 세 기준 모두 충족. LLM을 임베딩 생성기로만 쓰는 가장 단순한 경로 |

광고 논문은 Taiji(Kuaishou, arXiv, 2) 한 편뿐이고 인용수와 게재 기준은 충족하지 못합니다.

### 전체 목록

| 논문 | 기관 | 게재처 | 인용 | 검증 | 광고 | 스터디 | 내용 |
|---|---|---|---|---|---|---|---|
| [RLMRec](https://arxiv.org/abs/2310.15950) (2023) | HKU | WWW | 520 | 공개 | | | LLM 표현으로 협업 필터링 표현 학습 보강 |
| [KAR](https://arxiv.org/abs/2306.10933) (2023) | Huawei, SJTU | RecSys | 241 | 배포 | | | LLM의 세계 지식을 미리 계산해 CTR 모델에 투입 |
| [LLM-ESR](https://arxiv.org/abs/2405.20646) (2024) | CityU HK | NeurIPS | 184 | 공개 | | | LLM 임베딩으로 롱테일 시퀀셜 추천 보강 |
| [LLMEmb](https://arxiv.org/abs/2409.19925) (2024) | CityU HK | AAAI | 105 | 공개 | | | LLM을 시퀀셜 추천용 임베딩 생성기로 사용 |
| [ClickPrompt](https://arxiv.org/abs/2310.09234) (2023) | SJTU, Huawei | WWW | 77 | 배포 | | | CTR 모델이 언어 모델용 프롬프트 생성 |
| [BAHE](https://arxiv.org/abs/2403.19347) (2024) | Ant Group | SIGIR | 67 | 배포 | | | 긴 텍스트 행동 이력의 LLM 기반 CTR 예측 |
| [LEARN](https://arxiv.org/abs/2405.03988) (2024) | Kuaishou | AAAI | 59 | 배포 | | | LLM 지식을 추천으로 이전 |
| [CTRL](https://arxiv.org/abs/2306.02841) (2023) | Huawei | ACM TORS | 57 | 배포 | | | 협업 모델과 언어 모델 정렬 |
| [Uni-CTR](https://arxiv.org/abs/2312.10743) (2023) | Huawei | ACM TOIS | 47 | 배포 | | | LLM 기반 멀티 도메인 CTR 통합 |
| [FLIP](https://arxiv.org/abs/2310.19453) (2023) | SJTU, Huawei | RecSys | 36 | 공개 | | | ID 모델과 언어 모델의 세밀한 정렬 |
| [Pre-train, Align, and Disentangle](https://arxiv.org/abs/2412.04107) † (2024) | Tencent 산학 (메모 기준) | SIGIR | 15 | 미확인 | | | LLM으로 시퀀셜 추천 강화 |
| [LEMUR](https://arxiv.org/abs/2511.10962) † (2025) | ByteDance | CIKM | 12 | 배포 | | | 엔드투엔드 멀티모달 추천 |
| [TokenMinds](https://arxiv.org/abs/2606.25147) † (2026) | Google/YouTube | arXiv | 5 | 배포 | | ✓ | 사전학습 유저 토큰·임베딩을 다운스트림에 제공 |
| [Taiji](https://arxiv.org/abs/2606.03866) (2026) | Kuaishou | arXiv | 2 | 배포 | ✓ | | LLM 보조 신호 방식, 광고 플랫폼 배포 |
| [Rethinking Semantic–Collaborative Integration](https://arxiv.org/abs/2604.22195) (2026) | 미확인 | SIGIR | 0 | 공개 | | ✓ | LLM 시맨틱 임베딩과 협업 임베딩의 정렬 대신 보완 융합 |

노션 서베이의 저자는 이 범주에서 KAR을 가장 주목할 연구로 꼽습니다. LLM을 추천기가 아니라 세계 지식의 공급원으로 한정하고 출력을 미리 계산해 서빙 비용 문제를 피했다는 설계 판단 때문입니다.

## 5. 페르소나·에이전트

인용수와 게재처 기준은 잘 충족하지만 광고추천 랭킹 백본과는 거리가 있습니다. 대화형 추천이나 오프라인 평가용 시뮬레이션을 검토할 때의 참고 목록입니다. 광고 도메인에서 이 방식을 쓴 논문은 기준에 맞는 것을 찾지 못했습니다.

### 1차 참고 논문

| 순서 | 논문 | 기관 | 게재처 | 인용 | 선정 이유 |
|---|---|---|---|---|---|
| 1 | [LLMs as Zero-Shot Conversational Recommenders](https://arxiv.org/abs/2308.10053) | UCSD, Netflix | CIKM | 322 | 세 기준 모두 충족. LLM이 콘텐츠 지식에 강하고 협업 지식에 약하다는 진단 |
| 2 | [InteRecAgent](https://arxiv.org/abs/2308.16505) | Microsoft Research | ACM TOIS | 317 | 세 기준 모두 충족, 저널 게재. LLM이 추천 도구를 호출하는 구조 |
| 3 | [RecMind](https://arxiv.org/abs/2308.14296) | Amazon | NAACL | 265 | 세 기준 모두 충족. LLM 기반 추천 에이전트 |
| 4 | [Agent4Rec](https://arxiv.org/abs/2310.10108) | NUS | SIGIR | 216 | 세 기준 모두 충족. LLM 에이전트로 사용자를 시뮬레이션하는 범주의 출발점 |
| 5 | [XRec](https://arxiv.org/abs/2406.02377) | HKU | EMNLP | 126 | 세 기준 모두 충족. LLM 기반 추천 설명 생성 |

### 전체 목록

| 논문 | 기관 | 게재처 | 인용 | 검증 | 광고 | 스터디 | 내용 |
|---|---|---|---|---|---|---|---|
| [LLMs as Zero-Shot Conversational Recommenders](https://arxiv.org/abs/2308.10053) (2023) | UCSD, Netflix | CIKM | 322 | 공개 | | | LLM은 콘텐츠 지식에 강하고 협업 지식에 약하다는 진단 |
| [InteRecAgent](https://arxiv.org/abs/2308.16505) (2023) | Microsoft Research | ACM TOIS | 317 | 공개 | | | LLM이 추천 도구를 호출하는 대화형 에이전트 |
| [RecMind](https://arxiv.org/abs/2308.14296) (2023) | Amazon | NAACL | 265 | 공개 | | | LLM 기반 추천 에이전트 |
| [Agent4Rec](https://arxiv.org/abs/2310.10108) (2023) | NUS | SIGIR | 216 | 공개 | | | LLM 에이전트로 사용자 시뮬레이션 |
| [XRec](https://arxiv.org/abs/2406.02377) (2024) | HKU | EMNLP | 126 | 공개 | | | LLM 기반 추천 설명 생성 |
| [How Reliable is Your Simulator?](https://arxiv.org/abs/2403.16416) (2024) | 미확인 | WWW | 57 | 공개 | | | LLM 사용자 시뮬레이터의 정답 누설 등 한계 분석 |
| [Rank-GRPO](https://arxiv.org/abs/2510.20150) (2025) | Cornell, Netflix | ICLR 2026 | 21 | 공개 | | ✓ | LLM 대화형 추천을 강화학습으로 정렬 |
| [More Than What Was Chosen](https://openreview.net/forum?id=WYfDoB44xy) (2026) | KAIST, SK Telecom | ICLR 2026 | 2 | 공개 | | ✓ | 노이즈 선호를 넘는 LLM 설명 가능 추천 |
| [RecGPT-Mobile](https://arxiv.org/abs/2605.04726) † (2026) | Alibaba (Taobao) | SIGIR | 2 | 배포 | | ✓ | 온디바이스 LLM 유저 의도 이해 |

## 6. 서빙·스케일링

LLM을 쓰지 않는 시퀀스·랭킹 모델이 많습니다. LLM식 스케일업의 비교 대상이자, 대형 모델을 실제로 돌리는 방법의 참고 자료입니다.

### 1차 참고 논문

| 순서 | 논문 | 기관 | 게재처 | 인용 | 선정 이유 |
|---|---|---|---|---|---|
| 1 | [Wukong](https://arxiv.org/abs/2403.02545) | Meta | ICML | 188 | 세 기준 모두 충족. 추천 모델의 스케일링 법칙, Meta GEM의 기반 구조 |
| 2 | [LONGER](https://arxiv.org/abs/2505.04421) | ByteDance | RecSys | 139 | 세 기준 모두 충족. 초장기 시퀀스를 산업 규모로 모델링 |
| 3 | [RankMixer](https://arxiv.org/abs/2507.15551) | ByteDance | CIKM | 131 | 세 기준 모두 충족. 랭킹 모델 스케일업 |
| 4 | [TWIN V2](https://arxiv.org/abs/2407.16357) | Kuaishou | CIKM | 92 | 인용 100회에는 못 미치지만 그다음 논문(41회)과 격차가 큼. 초장기 행동 시퀀스 CTR 모델링 |

광고 논문 중에서는 ExFM(Meta, WWW, 28)이 세 기준을 가장 잘 충족합니다.

### 전체 목록

| 논문 | 기관 | 게재처 | 인용 | 검증 | 광고 | 스터디 | 내용 |
|---|---|---|---|---|---|---|---|
| [Wukong](https://arxiv.org/abs/2403.02545) (2024) | Meta | ICML | 188 | 배포 | | | 추천 스케일링 법칙 (GEM의 기반 구조) |
| [LONGER](https://arxiv.org/abs/2505.04421) (2025) | ByteDance | RecSys | 139 | 배포 | | | 초장기 시퀀스 모델링 |
| [RankMixer](https://arxiv.org/abs/2507.15551) (2025) | ByteDance | CIKM | 131 | 배포 | | | 랭킹 모델 스케일업 |
| [TWIN V2](https://arxiv.org/abs/2407.16357) (2024) | Kuaishou | CIKM | 92 | 배포 | | | 초장기 행동 시퀀스 CTR 모델링 |
| [Scaling New Frontiers](https://arxiv.org/abs/2412.00714) (2024) | Huawei Noah's Ark | arXiv | 41 | 공개 | | | HSTU 기반 대형 추천 모델 스케일링 분석 |
| Make It Long, Keep It Fast (2026) | ByteDance (Douyin) | WWW | 34 | 배포 | | | 10k 길이 시퀀스 엔드투엔드 모델링 |
| [ExFM](https://arxiv.org/abs/2502.17494) (2025) | Meta | WWW | 28 | 배포 | ✓ | | 초대형 파운데이션 모델을 광고에 서빙하는 증류 구조 |
| [TransAct V2](https://arxiv.org/abs/2506.02267) (2025) | Pinterest | CIKM | 26 | 배포 | | | 평생 행동 시퀀스 모델링 |
| [LiRank](https://arxiv.org/abs/2402.06859) (2024) | LinkedIn | KDD | 26 | 배포 | | | 산업 대규모 랭킹 모델 |
| [DV365](https://arxiv.org/abs/2506.00450) (2025) | Meta | KDD | 19 | 배포 | | | 인스타그램 초장기 유저 이력 임베딩 |
| [VISTA (Massive Memorization)](https://arxiv.org/abs/2510.22049) (2025) | Meta, Yale | ICLR 2026 | 18 | 배포 | | ✓ | 수백 조 파라미터 생성 추천의 산업 확장성 |
| [MixFormer](https://arxiv.org/abs/2602.14110) (2026) | ByteDance | KDD | 18 | 배포 | | | dense와 시퀀스를 함께 스케일업 |
| [Meta Lattice](https://arxiv.org/abs/2512.09200) (2025) | Meta | KDD | 8 | 배포 | ✓ | | 광고 추천 모델 공간 재설계 |
| [LoopFM](https://arxiv.org/abs/2605.29280) (2026) | Meta | arXiv | 6 | 배포 | | ✓ | 파운데이션 모델의 과거 표현을 서빙 모델로 전달 |
| [Rec-Distill](https://arxiv.org/abs/2605.29755) (2026) | ByteDance | arXiv | 4 | 배포 | | ✓ | 대형 추천 모델 증류 파이프라인 |
| [IAT](https://arxiv.org/abs/2604.08933) (2026) | ByteDance | arXiv | 4 | 배포 | | ✓ | 인스턴스를 토큰으로 압축한 시퀀스 모델링 |
| [The Pitfall of Scaling Up](https://arxiv.org/abs/2606.21911) (2026) | 미확인 | KDD | 3 | 공개 | | ✓ | 트랜스포머 추천 스케일업 시 인기 편향 증폭 |

논문은 아니지만 Meta 광고의 GEM 엔지니어링 블로그도 함께 볼 만합니다.

- [GEM (2025-11)](https://engineering.fb.com/2025/11/10/ml-applications/metas-generative-ads-model-gem-the-central-brain-accelerating-ads-recommendation-ai-innovation/): 인스타그램 광고 전환 5%, 페이스북 피드 3% 증가 보고
- [GEM 후속 (2026-10)](https://engineering.fb.com/2026/10/13/ml-applications/metas-generative-ads-model-gem-scaling-the-central-model-and-compute-engine-for-frontier-ads-ai): 단일 중앙 모델과 Kunlun 구조

## 7. 서베이

### 1차 참고 논문

| 순서 | 논문 | 기관 | 게재처 | 인용 | 선정 이유 |
|---|---|---|---|---|---|
| 1 | [A Survey on LLMs for Recommendation](https://arxiv.org/abs/2305.19860) | USTC 외 | World Wide Web 저널 | 1,096 | 서베이 중 인용 최상위, 저널 게재 |
| 2 | [Recommender Systems in the Era of LLMs](https://arxiv.org/abs/2307.02046) | HK PolyU 외 | IEEE TKDE | 634 | 저널 게재. 사전학습·파인튜닝·프롬프팅 관점의 정리 |
| 3 | [How Can Recommender Systems Benefit from LLMs](https://arxiv.org/abs/2306.05817) | SJTU, Huawei | ACM TOIS | 485 | 저널 게재, 산업 기관 참여. "어디에, 어떻게 LLM을 넣는가" 분류 |

### 전체 목록

| 논문 | 기관 | 게재처 | 인용 |
|---|---|---|---|
| [A Survey on LLMs for Recommendation](https://arxiv.org/abs/2305.19860) | USTC 외 | World Wide Web 저널 | 1,096 |
| [Recommender Systems in the Era of LLMs](https://arxiv.org/abs/2307.02046) | HK PolyU 외 | IEEE TKDE | 634 |
| [How Can Recommender Systems Benefit from LLMs](https://arxiv.org/abs/2306.05817) | SJTU, Huawei | ACM TOIS | 485 |
| [Cold-Start Recommendation in the Era of LLMs](https://arxiv.org/abs/2501.01945) | 다기관 | arXiv | 77 |
| [A Survey on Generative Recommendation](https://arxiv.org/abs/2510.27157) | 미확인 | AI Open (저널) | 38 |

## 8. 평가와 근거의 신뢰도

LLM 추천 논문의 성능 주장을 어디까지 믿을지 판단하는 근거입니다. 사전학습 누출이나 벤치마크 적합성 문제는 주로 "공개" 검증 논문에 해당합니다.

### 1차 참고 논문

| 순서 | 논문 | 기관 | 게재처 | 인용 | 선정 이유 |
|---|---|---|---|---|---|
| 1 | [Biases in ChatGPT-based Recommender Systems](https://arxiv.org/abs/2401.10545) | Politecnico di Bari | ACM TORS | 95 | 이 장에서 인용 최상위, 저널 게재 |
| 2 | [Do LLMs Memorize Recommendation Datasets?](https://arxiv.org/abs/2505.10212) | Politecnico di Bari | SIGIR | 40 | SIGIR 게재. 공개 벤치마크 결과를 믿을 수 있는지에 대한 직접 검증 |

이 장은 3편뿐이라 2편만 골랐습니다.

### 전체 목록

| 논문 | 기관 | 게재처 | 인용 | 내용 |
|---|---|---|---|---|
| [Biases in ChatGPT-based Recommender Systems](https://arxiv.org/abs/2401.10545) (2024) | Politecnico di Bari | ACM TORS | 95 | 공급자 공정성, 시간 안정성, 최신성 편향 |
| [LLMs as RecSys: Popularity Bias](https://arxiv.org/abs/2406.01285) (2024) | 미확인 | arXiv | 47 | LLM 추천의 인기 편향 분석 |
| [Do LLMs Memorize Recommendation Datasets?](https://arxiv.org/abs/2505.10212) (2025) | Politecnico di Bari | SIGIR | 40 | LLM의 MovieLens-1M 암기 여부 검증 |

---

## 유의사항

- 적용 방식 배정과 "검증" 열은 대부분 초록 수준의 이해로 채웠습니다. 본문을 직접 확인한 것은 GenRec과 위키 스터디 노트가 있는 논문(✓)입니다.
- †로 표시한 논문은 다른 방식으로도 볼 수 있습니다. 예를 들어 LLaTTE는 서빙·스케일링, MTGR과 URM은 시맨틱 ID, TokenMinds는 점수화로도 분류할 수 있습니다.
- 학술지(저널) 게재는 서베이와 InstructRec, CoLLM, BIGRec, CTRL, Uni-CTR, InteRecAgent, LIGER 정도이고, 이 분야의 주요 성과는 대부분 학회(KDD, RecSys, WWW, NeurIPS, ICML) 논문입니다. "학술지 게재"만 기준으로 삼으면 핵심 산업 논문이 거의 빠집니다.
- COBRA와 PLUM의 게재처는 Semantic Scholar 표기이며 원문 확인이 필요합니다.
- ICLR 2026 논문 5편은 Semantic Scholar가 arXiv 공개 연도(2025)로 표기합니다. 게재처는 위키 스터디 페이지 기준입니다.
- NEO와 GLIDE는 위키 제목과 arXiv 제목이 달라서, 같은 날짜 스터디 글의 Spotify 논문 두 편에 대응시켰습니다. 링크가 다르면 수정이 필요합니다.
- 아지트 스터디 글에서 논문 제목을 자동 추출했기 때문에, 영어 4단어 미만이거나 숫자로 시작하는 제목은 누락됐을 수 있습니다.
- 인용이 거의 없거나 소속을 확인하지 못해 뺀 논문: [AdNanny](https://arxiv.org/abs/2602.01563), [Fine-Tuned LLM as a Complementary Predictor](https://arxiv.org/abs/2605.27856), MiniOneRec, KuaiFormer, OneSearch-V2, TM20K, TGR, Benchmark Leakage Trap, The Recall Ceiling of LLM Recommendation Reranking 등.
