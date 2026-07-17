# AGENTS.md

> Project memory for Antigravity CLI in this workspace. Read this fully before starting any task.

---

## 0. GROUND RULES (그라운드 룰)

1. **상호 동의 후 실행 (Consent Before Action)**
   - **중요**: 새로운 코드 작성, 파일 수정, 명령어 실행 등 어떠한 작업이든 시작하기 전에 **항상 계획(Plan)을 먼저 상세히 제안**해야 합니다.
   - 사용자가 계획을 확인하고 **동의(승인)한 이후에만 실행**에 옮깁니다.
2. **응답 언어 (Response Language)**
   - 설명과 분석은 한국어(Korean)로 진행합니다. 단, 코드/주석/식별자/로그 등은 영어(English) 작성을 권장합니다.
3. **태스크 개요 (Task Overview)**
   - 목표: 기상 예보 데이터(GFS, LDAPS) 및 메타정보를 활용하여 2025년 3개 KPX 그룹의 시간별 풍력 발전량(kWh) 예측.
   - 대상 컬럼: `kpx_group_1`, `kpx_group_2`, `kpx_group_3`

---

## 1. PROJECT STRUCTURE (프로젝트 구조)

```
baram2026/
  open_origin/            # 제공 원본 데이터 폴더
    train/                # 학습용 CSV 데이터 (GFS, LDAPS, SCADA, Labels)
    test/                 # 평가용 CSV 데이터 (GFS, LDAPS)
    info.xlsx             # 메타 데이터 정보
    data_description.md   # 한글 데이터 설명서
    sample_submission.csv # 제출 양식
  
  # 문서 파일
  AGENTS.md                 # 본 에이전트 그라운드 룰 및 메모리 파일
```

---

