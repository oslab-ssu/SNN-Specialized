# SNN-DNN SNN-Specialized Profiling 
코드 삽입을 통해 SNN에게 특화된 지표들을 수집합니다.

## 환경 세팅 (Prerequisites)
- **OS:** Ubuntu (WSL2 `5.15.167.4-microsoft-standard` 테스트 완료)
- **Python:** `3.12.3`

### 1. 파이썬 가상환경 및 패키지 설치
```bash
python3 -m venv venv
source venv/bin/activate

# 요구 패키지 설치
pip install -r requirements.txt
```

## 실행 가이드 (Quick Start)
### 단계 1: 쉘 스크립트 실행

```bash
chmod +x src/run.sh
./src/run.sh
```

### 단계 2: 결과확인
표준 출력에서 프로파일링 정보를 확인할 수 있습니다.

#### 실행 요약 결과 예시
<img width="389" height="404" alt="image" src="https://github.com/user-attachments/assets/d5e7bff5-30f6-4b23-be63-fe680616ab93" />
